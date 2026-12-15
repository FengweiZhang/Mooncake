#include "real_client.h"
#include "file_storage.h"

namespace mooncake {
namespace {
tl::expected<DirectRead, ErrorCode> Resolve(const QueryResult &query,
                                            Client &client,
                                            FileStorage &storage,
                                            const std::string &endpoint,
                                            const std::string &key) {
    if (query.IsLeaseExpired()) return tl::unexpected(ErrorCode::LEASE_EXPIRED);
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

GetPlan RealClient::PlanGetBatches(
    const std::vector<std::string> &keys,
    const std::vector<std::vector<void *>> &buffers,
    const std::vector<std::vector<size_t>> &sizes) {
    GetPlan plan;
    std::shared_lock lock(direct_io_mutex_);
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
    if (!batch) return {};
    std::shared_lock lock(direct_io_mutex_);
    std::vector<int> results(batch->indices_.size(),
                             static_cast<int>(ErrorCode::INVALID_PARAMS));
    if (closed_ || !executor_ || batch->owner_.lock() != executor_ ||
        batch->submitted_.exchange(true))
        return results;
    auto status = executor_->Execute(batch->reads_, qps, results);
    if (status == ErrorCode::OBJECT_REPLICA_BUSY) {
        batch->submitted_ = false;
    } else {
        batch->reads_.clear();
    }
    if (status != ErrorCode::OK) {
        for (int &result : results) {
            if (result >= 0) result = static_cast<int>(status);
        }
    }
    return results;
}
}  // namespace mooncake
