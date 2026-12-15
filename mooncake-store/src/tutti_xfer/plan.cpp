#include "real_client.h"
#include "file_storage.h"

namespace mooncake {
namespace {
tl::expected<DirectRead, ErrorCode> Resolve(const QueryResult &query,
                                            Client &client,
                                            FileStorage &storage,
                                            const std::string &endpoint,
                                            const std::string &key,
                                            bool require_lease = true) {
    if (require_lease && query.IsLeaseExpired())
        return tl::unexpected(ErrorCode::LEASE_EXPIRED);
    if (query.object_checksum) return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    for (const auto &replica : query.replicas) {
        if (!replica.is_local_disk_replica() ||
            replica.status != ReplicaStatus::COMPLETE)
            continue;
        const auto &disk = replica.get_local_disk_descriptor();
        if (disk.client_id != client.getClientId() ||
            disk.transport_endpoint != endpoint)
            continue;
        if (disk.object_size > INT_MAX)
            return tl::unexpected(ErrorCode::BUFFER_OVERFLOW);
        TenantId tenant(query.resolved_tenant_id.value_or(client.tenant_id()));
        auto source = storage.AcquireReadPlan(tenant, key, disk.object_size);
        if (!source) return tl::unexpected(source.error());
        return DirectRead{std::move(*source), query.lease_timeout, {}, {}};
    }
    return tl::unexpected(ErrorCode::INVALID_REPLICA);
}

// Claim only the effective bytes. Roll back a rejected item's earlier slices.
bool Claim(const std::vector<DirectSlice> &slices,
           std::map<uintptr_t, uintptr_t> &ranges) {
    for (size_t i = 0; i < slices.size(); ++i) {
        const auto begin = slices[i].address;
        const auto end = begin + slices[i].size;
        auto next = ranges.lower_bound(begin);
        if ((next != ranges.end() && end > next->first) ||
            (next != ranges.begin() && std::prev(next)->second > begin)) {
            for (size_t j = 0; j < i; ++j) ranges.erase(slices[j].address);
            return false;
        }
        ranges.emplace_hint(next, begin, end);
    }
    return true;
}
}  // namespace

std::vector<int> RealClient::BatchLocalDiskStatus(
    const std::vector<std::string> &keys, bool grant_lease) {
    std::shared_lock lock(direct_io_mutex_);
    if (!executor_ || closed_ || !client_ || !file_storage_)
        return std::vector<int>(keys.size(),
                                static_cast<int>(ErrorCode::NOT_SUPPORTED));
    if (keys.empty()) return {};
    const auto queries = grant_lease ? client_->BatchQuery(keys)
                                     : client_->BatchQueryReadOnly(keys);
    std::vector<int> results(keys.size(), 0);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i >= queries.size()) {
            results[i] = static_cast<int>(ErrorCode::INTERNAL_ERROR);
        } else if (!queries[i]) {
            if (queries[i].error() != ErrorCode::OBJECT_NOT_FOUND)
                results[i] = static_cast<int>(queries[i].error());
        } else {
            auto read = Resolve(*queries[i], *client_, *file_storage_,
                                local_rpc_addr, keys[i], grant_lease);
            results[i] = read && executor_->CheckSource(*read) == ErrorCode::OK;
        }
    }
    return results;
}

GetPlan RealClient::PlanGetBatches(
    const std::vector<std::string> &keys,
    const std::vector<std::vector<void *>> &buffers,
    const std::vector<std::vector<size_t>> &sizes) {
    GetPlan plan;
    std::shared_lock direct_lock(direct_io_mutex_);
    if (!executor_ || closed_ || !client_ || !file_storage_ ||
        keys.size() != buffers.size() || keys.size() != sizes.size()) {
        const auto code =
            executor_ ? ErrorCode::INVALID_PARAMS : ErrorCode::NOT_SUPPORTED;
        for (size_t i = 0; i < keys.size(); ++i)
            plan.errors[i] = static_cast<int>(code);
        return plan;
    }
    if (keys.empty()) return plan;
    const auto queries = client_->BatchQuery(keys);
    std::map<uintptr_t, uintptr_t> ranges;
    const size_t limit = executor_->MaxContexts();
    size_t used = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i >= queries.size() || !queries[i]) {
            plan.errors[i] =
                static_cast<int>(i >= queries.size() ? ErrorCode::INTERNAL_ERROR
                                                     : queries[i].error());
            continue;
        }
        auto read = Resolve(*queries[i], *client_, *file_storage_,
                            local_rpc_addr, keys[i]);
        if (!read) {
            plan.errors[i] = static_cast<int>(read.error());
            continue;
        }
        auto status = executor_->Map(*read, buffers[i], sizes[i]);
        const size_t count = read->slices.size();
        if (status == ErrorCode::OK && count > limit) {
            LOG(ERROR) << "Input " << i << " needs " << count
                       << " contexts, limit " << limit;
            status = ErrorCode::BUFFER_OVERFLOW;
        }
        if (status == ErrorCode::OK && !Claim(read->slices, ranges))
            status = ErrorCode::INVALID_PARAMS;
        if (status != ErrorCode::OK) {
            plan.errors[i] = static_cast<int>(status);
            continue;
        }
        if (plan.batches.empty() || used + count > limit) {
            auto &batch =
                plan.batches.emplace_back(std::make_shared<GetBatch>());
            batch->owner_ = executor_;
            used = 0;
        }
        auto &batch = *plan.batches.back();
        batch.indices_.push_back(i);
        batch.reads_.push_back(std::move(*read));
        used += count;
    }
    std::lock_guard guard(plans_mutex_);
    std::erase_if(plans_, [](const auto &weak) { return weak.expired(); });
    plans_.insert(plans_.end(), plan.batches.begin(), plan.batches.end());
    return plan;
}

std::vector<int> RealClient::GetPlannedBatch(
    const std::shared_ptr<GetBatch> &batch, const std::vector<uint32_t> &qps) {
    auto handle = SubmitGet(batch, std::nullopt, qps);
    if (!handle)
        return std::vector<int>(batch ? batch->Indices().size() : 0,
                                static_cast<int>(handle.error()));
    // CPU launch completes on the submitting thread.
    auto result = QueryBatchGet(*handle);
    if (!result) throw std::runtime_error("CPU GET is still in flight");
    return std::move(*result);
}

GetSubmission RealClient::SubmitBatchGet(
    const std::vector<std::string> &keys,
    const std::vector<std::vector<void *>> &buffers,
    const std::vector<std::vector<size_t>> &sizes, uintptr_t stream,
    const std::vector<uint32_t> &qps) {
    auto plan = PlanGetBatches(keys, buffers, sizes);
    std::vector<int> results(keys.size(),
                             static_cast<int>(ErrorCode::BUFFER_OVERFLOW));
    for (auto [index, error] : plan.errors) results[index] = error;
    if (plan.batches.size() == 1)
        return SubmitGet(plan.batches.front(), stream, qps, std::move(results));
    if (plan.batches.size() > 1)
        LOG(ERROR) << "Use plan_get_batches to submit " << plan.batches.size()
                   << " batches";
    auto handle = std::make_shared<GetBatchHandle>();
    handle->owner_ = executor_;
    handle->results_ = std::move(results);
    return handle;
}

GetSubmission RealClient::SubmitPlannedBatch(
    const std::shared_ptr<GetBatch> &batch, uintptr_t stream,
    const std::vector<uint32_t> &qps) {
    return SubmitGet(batch, stream, qps);
}

GetSubmission RealClient::SubmitGet(const std::shared_ptr<GetBatch> &batch,
                                    std::optional<uintptr_t> stream,
                                    const std::vector<uint32_t> &qps,
                                    std::vector<int> results) {
    std::shared_lock lock(direct_io_mutex_);
    if (!batch || closed_ || !executor_ || batch->owner_.lock() != executor_ ||
        batch->submitted_.exchange(true))
        return tl::unexpected(ErrorCode::INVALID_PARAMS);

    auto handle = std::make_shared<GetBatchHandle>();
    handle->owner_ = executor_;
    if (!results.empty()) handle->indices_ = batch->indices_;
    handle->results_ = std::move(results);
    // Publish before launch. Close waits for the shared lock, even if Python
    // discards its handle or fails to allocate the wrapper.
    {
        std::lock_guard guard(async_gets_mutex_);
        async_gets_.insert(handle);
    }
    tl::expected<std::shared_ptr<TuttiXferRequest>, ErrorCode> request;
    try {
        request = executor_->Submit(batch->reads_, qps, stream);
    } catch (...) {
        std::lock_guard guard(async_gets_mutex_);
        async_gets_.erase(handle);
        throw;
    }
    if (!request) {
        std::lock_guard guard(async_gets_mutex_);
        async_gets_.erase(handle);
        if (request.error() == ErrorCode::OBJECT_REPLICA_BUSY)
            batch->submitted_ = false;
        else
            batch->reads_.clear();
        return tl::unexpected(request.error());
    }
    handle->request_ = std::move(*request);
    batch->reads_.clear();
    return handle;
}

std::optional<std::vector<int>> RealClient::QueryBatchGet(
    const std::shared_ptr<GetBatchHandle> &handle) {
    std::shared_lock lock(direct_io_mutex_);
    if (!handle || !executor_ || handle->owner_.lock() != executor_)
        return std::vector<int>{static_cast<int>(ErrorCode::INVALID_PARAMS)};
    return PollGet(handle);
}

std::optional<std::vector<int>> RealClient::PollGet(
    const std::shared_ptr<GetBatchHandle> &handle) {
    std::lock_guard handle_lock(handle->mutex_);
    if (!handle->request_) return handle->results_;
    auto values = executor_->Query(handle->request_);
    if (!values) return std::nullopt;
    if (handle->indices_.empty()) {
        handle->results_ = std::move(*values);
    } else {
        for (size_t i = 0; i < values->size(); ++i)
            handle->results_[handle->indices_[i]] = (*values)[i];
    }
    handle->request_.reset();
    std::lock_guard guard(async_gets_mutex_);
    async_gets_.erase(handle);
    return handle->results_;
}

ErrorCode RealClient::CloseDirectExecutor() {
    std::unique_lock lock(direct_io_mutex_);
    for (auto &weak : plans_) {
        if (auto batch = weak.lock()) batch->reads_.clear();
    }
    plans_.clear();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    try {
        while (!async_gets_.empty() &&
               std::chrono::steady_clock::now() < deadline) {
            auto handle = *async_gets_.begin();
            if (!PollGet(handle))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    } catch (const std::exception &e) {
        LOG(ERROR) << "Failed to drain tutti-xfer: " << e.what();
    }
    for (const auto &handle : async_gets_) executor_->Retain(handle->request_);
    return executor_->Close();
}
}  // namespace mooncake
