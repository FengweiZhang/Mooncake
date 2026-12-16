#include "real_client.h"
#include "file_storage.h"

namespace mooncake {

tl::expected<std::shared_ptr<DirectSource>, ErrorCode>
RealClient::ResolveDirectSource(
    const tl::expected<QueryResult, ErrorCode> &query, const std::string &key,
    bool require_lease) {
    if (!query) return tl::unexpected(query.error());
    if (require_lease && query->IsLeaseExpired())
        return tl::unexpected(ErrorCode::LEASE_EXPIRED);
    if (query->object_checksum) return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    for (const auto &replica : query->replicas) {
        if (!replica.is_local_disk_replica() ||
            replica.status != ReplicaStatus::COMPLETE)
            continue;
        const auto &disk = replica.get_local_disk_descriptor();
        if (disk.client_id != client_->getClientId() ||
            disk.transport_endpoint != local_rpc_addr)
            continue;
        if (disk.object_size > INT_MAX)
            return tl::unexpected(ErrorCode::BUFFER_OVERFLOW);
        TenantId tenant(
            query->resolved_tenant_id.value_or(client_->tenant_id()));
        auto bucket =
            file_storage_->AcquireReadPlan(tenant, key, disk.object_size);
        if (!bucket) return tl::unexpected(bucket.error());
        auto source = std::make_shared<DirectSource>(
            DirectSource{key, std::move(*bucket), query->lease_timeout, {}});
        auto status = executor_->CheckSource(*source);
        if (status != ErrorCode::OK) return tl::unexpected(status);
        return source;
    }
    return tl::unexpected(ErrorCode::INVALID_REPLICA);
}

namespace {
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
            results[i] = ResolveDirectSource(queries[i], keys[i], grant_lease)
                             .has_value();
        }
    }
    return results;
}

std::vector<int> RealClient::StartDirectSessions(
    const std::vector<std::string> &keys) {
    std::shared_lock direct_lock(direct_io_mutex_);
    std::vector<int> results(keys.size(),
                             static_cast<int>(ErrorCode::INVALID_PARAMS));
    if (keys.empty() || closed_ || !client_ || !file_storage_) return results;
    const auto queries = client_->BatchQuery(keys);
    if (queries.size() != keys.size())
        return std::vector<int>(keys.size(),
                                static_cast<int>(ErrorCode::RPC_FAIL));
    std::vector<tl::expected<std::shared_ptr<DirectSource>, ErrorCode>> sources;
    sources.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i)
        sources.push_back(ResolveDirectSource(queries[i], keys[i]));
    std::lock_guard lock(session_mutex_);
    const auto now = std::chrono::steady_clock::now();
    for (size_t i = 0; i < keys.size(); ++i) {
        auto &source = sources[i];
        if (source && now < (*source)->deadline) {
            direct_get_sessions_[keys[i]] = std::move(*source);
            results[i] = 0;
        } else {
            results[i] = static_cast<int>(source ? ErrorCode::LEASE_EXPIRED
                                                 : source.error());
            direct_get_sessions_.erase(keys[i]);
        }
    }
    return results;
}

GetPlan RealClient::PlanGetBatches(
    const std::vector<std::string> &keys,
    const std::vector<std::vector<void *>> &buffers,
    const std::vector<std::vector<size_t>> &sizes,
    const std::vector<std::vector<size_t>> *src_offsets) {
    GetPlan plan;
    std::shared_lock direct_lock(direct_io_mutex_);
    if (!executor_ || closed_ || !client_ || !file_storage_ ||
        keys.size() != buffers.size() || keys.size() != sizes.size() ||
        (src_offsets && keys.size() != src_offsets->size())) {
        const auto code =
            executor_ ? ErrorCode::INVALID_PARAMS : ErrorCode::NOT_SUPPORTED;
        for (size_t i = 0; i < keys.size(); ++i)
            plan.errors[i] = static_cast<int>(code);
        return plan;
    }
    if (keys.empty()) return plan;
    std::vector<std::shared_ptr<DirectSource>> sessions;
    std::vector<tl::expected<QueryResult, ErrorCode>> queries;
    if (src_offsets) {
        sessions.resize(keys.size());
        std::lock_guard lock(session_mutex_);
        const auto now = std::chrono::steady_clock::now();
        for (size_t i = 0; i < keys.size(); ++i) {
            auto it = direct_get_sessions_.find(keys[i]);
            if (it == direct_get_sessions_.end()) {
                plan.errors[i] = static_cast<int>(ErrorCode::INVALID_PARAMS);
            } else if (now >= it->second->deadline) {
                plan.errors[i] = static_cast<int>(ErrorCode::LEASE_EXPIRED);
            } else {
                sessions[i] = it->second;
            }
        }
        for (auto [i, error] : plan.errors)
            if (error == static_cast<int>(ErrorCode::LEASE_EXPIRED))
                direct_get_sessions_.erase(keys[i]);
    } else {
        queries = client_->BatchQuery(keys);
    }
    std::map<uintptr_t, uintptr_t> ranges;
    const size_t limit = executor_->MaxContexts();
    size_t used = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        DirectRead read;
        if (src_offsets) {
            if (!sessions[i]) continue;
            read.source = std::move(sessions[i]);
        } else {
            if (i >= queries.size()) {
                plan.errors[i] = static_cast<int>(ErrorCode::RPC_FAIL);
                continue;
            }
            auto source = ResolveDirectSource(queries[i], keys[i]);
            if (!source) {
                plan.errors[i] = static_cast<int>(source.error());
                continue;
            }
            read.source = std::move(*source);
        }
        auto status =
            executor_->Map(read, buffers[i], sizes[i],
                           src_offsets ? &(*src_offsets)[i] : nullptr);
        const size_t count = read.slices.size();
        if (status == ErrorCode::OK && count > limit) {
            LOG(ERROR) << "Input " << i << " needs " << count
                       << " contexts, limit " << limit;
            status = ErrorCode::BUFFER_OVERFLOW;
        }
        if (status == ErrorCode::OK && !Claim(read.slices, ranges))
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
        if (src_offsets) {
            batch.sessions_.push_back(read.source);
            read.source.reset();
        }
        batch.reads_.push_back(std::move(read));
        used += count;
    }
    std::lock_guard guard(plans_mutex_);
    std::erase_if(plans_, [](const auto &weak) { return weak.expired(); });
    plans_.insert(plans_.end(), plan.batches.begin(), plan.batches.end());
    return plan;
}

std::vector<int> RealClient::GetDirectBatch(size_t count, const GetPlan &plan) {
    std::vector<int> results(count,
                             static_cast<int>(ErrorCode::BUFFER_OVERFLOW));
    for (const auto &[index, error] : plan.errors) results[index] = error;
    if (plan.batches.size() > 1) {
        LOG(ERROR) << "Use plan_get_batches to submit " << plan.batches.size()
                   << " batches";
    } else if (!plan.batches.empty()) {
        const auto &batch = plan.batches.front();
        auto values = GetPlannedBatch(batch);
        for (size_t i = 0; i < values.size(); ++i)
            results[batch->indices_[i]] = values[i];
    }
    return results;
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
    const std::vector<uint32_t> &qps,
    const std::vector<std::vector<size_t>> *src_offsets) {
    auto plan = PlanGetBatches(keys, buffers, sizes, src_offsets);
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
        std::lock_guard guard(session_mutex_);
        // Pointer identity distinguishes a restarted key from the planned
        // generation. The request keeps accepted sources alive across end.
        for (size_t i = 0; i < batch->sessions_.size(); ++i) {
            auto source = batch->sessions_[i].lock();
            if (!source) continue;
            auto current = direct_get_sessions_.find(source->key);
            if (current != direct_get_sessions_.end() &&
                current->second == source)
                batch->reads_[i].source = std::move(source);
        }
        async_gets_.insert(handle);
    }
    tl::expected<std::shared_ptr<TuttiXferRequest>, ErrorCode> request;
    try {
        request = executor_->Submit(batch->reads_, qps, stream);
    } catch (...) {
        std::lock_guard guard(session_mutex_);
        async_gets_.erase(handle);
        batch->reads_.clear();
        throw;
    }
    if (!request) {
        std::lock_guard guard(session_mutex_);
        async_gets_.erase(handle);
        if (request.error() == ErrorCode::OBJECT_REPLICA_BUSY) {
            for (size_t i = 0; i < batch->sessions_.size(); ++i)
                batch->reads_[i].source.reset();
            batch->submitted_ = false;
        } else {
            batch->reads_.clear();
        }
        return tl::unexpected(request.error());
    }
    handle->sessions_ = std::move(batch->sessions_);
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
    std::lock_guard guard(session_mutex_);
    for (size_t i = 0; i < handle->sessions_.size(); ++i) {
        const size_t index = handle->indices_.empty() ? i : handle->indices_[i];
        if (handle->results_[index] !=
            static_cast<int>(ErrorCode::LEASE_EXPIRED))
            continue;
        auto source = handle->sessions_[i].lock();
        if (!source) continue;
        auto current = direct_get_sessions_.find(source->key);
        if (current != direct_get_sessions_.end() && current->second == source)
            direct_get_sessions_.erase(current);
    }
    handle->sessions_.clear();
    handle->request_.reset();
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
    {
        std::lock_guard guard(session_mutex_);
        direct_get_sessions_.clear();
    }
    return executor_->Close();
}
}  // namespace mooncake
