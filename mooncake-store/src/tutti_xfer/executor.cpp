#include "tutti_xfer_executor.h"

#ifdef STORE_USE_TUTTI_XFER
#include <filesystem>
#include <map>
#include <mutex>
#include <glog/logging.h>
#include <tutti_xfer/tutti_xfer.h>
#ifdef TUTTI_USE_CUDA
#include <cuda.h>
#endif
#endif

namespace mooncake {
#ifdef STORE_USE_TUTTI_XFER
namespace {
namespace tx = tutti_xfer;
namespace fs = std::filesystem;

ErrorCode Translate(const tx::Status &status) {
    if (status.ok()) return ErrorCode::OK;
    LOG(ERROR) << "tutti-xfer: " << status.message();
    switch (status.code()) {
        case tx::StatusCode::INVALID_ARGUMENT:
        case tx::StatusCode::OUT_OF_RANGE:
            return ErrorCode::INVALID_PARAMS;
        case tx::StatusCode::UNSUPPORTED:
            return ErrorCode::NOT_SUPPORTED;
        case tx::StatusCode::BUSY:
        case tx::StatusCode::RESOURCE_EXHAUSTED:
            return ErrorCode::OBJECT_REPLICA_BUSY;
        default:
            return ErrorCode::INTERNAL_ERROR;
    }
}

struct Registration {
    size_t size;
    tx::MemoryHandle handle;
};

class Executor final : public TuttiXferExecutor {
   public:
    explicit Executor(std::unique_ptr<tx::Runtime> runtime, fs::path root)
        : runtime_(std::move(runtime)), root_(std::move(root)) {}

    bool OwnsDirectory(const std::string &path) const override {
        std::error_code ec;
        auto relative = fs::relative(path, root_, ec);
        return !ec && !relative.empty() && *relative.begin() != "..";
    }

    tl::expected<void, ErrorCode> Register(void *base, size_t size) override {
        const auto start = reinterpret_cast<uintptr_t>(base);
        if (!base || !size || size > UINTPTR_MAX - start || start % 65536 ||
            size % runtime_->device_info().nvme_command_bytes) {
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        }
        std::lock_guard lock(mutex_);
        auto next = memory_.lower_bound(start);
        if (next != memory_.end() && next->first == start &&
            next->second.size == size)
            return {};
        if ((next != memory_.end() && next->first < start + size) ||
            (next != memory_.begin() &&
             std::prev(next)->first + std::prev(next)->second.size > start)) {
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        }
#ifdef TUTTI_USE_CUDA
        CUmemorytype type{};
        CUdeviceptr allocation = 0;
        size_t bytes = 0;
        if (cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                  start) != CUDA_SUCCESS ||
            type != CU_MEMORYTYPE_DEVICE ||
            cuMemGetAddressRange(&allocation, &bytes, start) != CUDA_SUCCESS ||
            size > bytes - (start - allocation)) {
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        }
#endif
        auto handle = runtime_->datapath().register_memory(base, size);
        if (!handle.ok()) return tl::unexpected(Translate(handle.status()));
        memory_.emplace(start, Registration{size, handle.value()});
        return {};
    }

    tl::expected<void, ErrorCode> Unregister(void *base) override {
        std::lock_guard lock(mutex_);
        auto it = memory_.find(reinterpret_cast<uintptr_t>(base));
        if (it == memory_.end())
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        auto status = runtime_->datapath().unregister_memory(it->second.handle);
        if (!status.ok()) return tl::unexpected(Translate(status));
        memory_.erase(it);
        return {};
    }

    ErrorCode Close() override {
        for (const auto &[base, region] : memory_) {
            auto status = runtime_->datapath().unregister_memory(region.handle);
            if (!status.ok()) return Translate(status);
        }
        memory_.clear();
        return Translate(runtime_->shutdown());
    }

   private:
    std::unique_ptr<tx::Runtime> runtime_;
    fs::path root_;
    std::mutex mutex_;
    std::map<uintptr_t, Registration> memory_;
};
}  // namespace
#endif

tl::expected<std::shared_ptr<TuttiXferExecutor>, ErrorCode>
TuttiXferExecutor::Create(const std::string &mode,
                          const std::string &config_path,
                          const std::string &initiator) {
    if (mode.empty()) return nullptr;
    if (mode != "tutti_xfer_required" || config_path.empty()) {
        return tl::unexpected(ErrorCode::INVALID_PARAMS);
    }
    if (initiator != "cpu") return tl::unexpected(ErrorCode::NOT_SUPPORTED);
#ifdef STORE_USE_TUTTI_XFER
    auto runtime = tx::Runtime::create(config_path);
    if (!runtime.ok()) {
        LOG(ERROR) << "Failed to start tutti-xfer: "
                   << runtime.status().message();
        return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    }
    const auto &info = runtime.value()->device_info();
    if (info.controllers.size() != 1 || !info.cpu_queue_count ||
        !info.max_contexts_per_request || !info.max_inflight_requests) {
        return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    }
    std::error_code ec;
    auto root = fs::canonical(info.controllers.front().view_path, ec);
    if (ec) return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    return std::make_shared<Executor>(std::move(runtime).value(), root);
#else
    return tl::unexpected(ErrorCode::NOT_SUPPORTED);
#endif
}
}  // namespace mooncake
