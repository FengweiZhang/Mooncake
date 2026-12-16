#include "tutti_xfer_executor.h"

#ifdef STORE_USE_TUTTI_XFER
#include "storage_backend.h"
#include <sys/stat.h>
#include <filesystem>
#include <map>
#include <mutex>
#include <glog/logging.h>
#include <tutti_xfer/tutti_xfer.h>
#ifdef TUTTI_USE_CUDA
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif
#endif

namespace mooncake {
#ifdef STORE_USE_TUTTI_XFER
namespace tx = tutti_xfer;
namespace fs = std::filesystem;

struct DirectFile {
    tx::FileHandle handle;
    std::weak_ptr<BucketMetadata> bucket;
    struct stat identity;

    bool Matches(const BucketReadPlan &source) const {
        struct stat current{};
        return bucket.lock() == source.guard.get() &&
               !source.guard.get()->retired &&
               stat(source.path.c_str(), &current) == 0 &&
               identity.st_dev == current.st_dev &&
               identity.st_ino == current.st_ino &&
               identity.st_size == current.st_size &&
               identity.st_ctim.tv_sec == current.st_ctim.tv_sec &&
               identity.st_ctim.tv_nsec == current.st_ctim.tv_nsec;
    }
};

namespace {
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
    uint64_t generation;
};

class Executor final : public TuttiXferExecutor,
                       public std::enable_shared_from_this<Executor> {
    struct Request final : TuttiXferRequest {
        tx::RequestHandle handle;
        std::vector<DirectRead> reads;
        std::vector<int> results;
        bool prepared = false;
        bool launched = false;
        bool retained = false;
    };

   public:
    Executor(std::unique_ptr<tx::Runtime> runtime, fs::path root, bool gpu)
        : runtime_(std::move(runtime)), root_(std::move(root)), gpu_(gpu) {}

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
        if (retained_) return tl::unexpected(ErrorCode::INTERNAL_ERROR);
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
        memory_.emplace(start,
                        Registration{size, handle.value(), ++generation_});
        return {};
    }

    tl::expected<void, ErrorCode> Unregister(void *base) override {
        std::lock_guard lock(mutex_);
        if (retained_) return tl::unexpected(ErrorCode::INTERNAL_ERROR);
        auto it = memory_.find(reinterpret_cast<uintptr_t>(base));
        if (it == memory_.end())
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        const uintptr_t end = it->first + it->second.size;
        auto active = active_.lower_bound(it->first);
        if ((active != active_.end() && active->first < end) ||
            (active != active_.begin() &&
             std::prev(active)->second > it->first))
            return tl::unexpected(ErrorCode::OBJECT_REPLICA_BUSY);
        auto status = runtime_->datapath().unregister_memory(it->second.handle);
        if (!status.ok()) return tl::unexpected(Translate(status));
        memory_.erase(it);
        return {};
    }

    size_t MaxContexts() const override {
        return runtime_->device_info().max_contexts_per_request;
    }

    size_t CommandBytes() const override {
        return runtime_->device_info().nvme_command_bytes;
    }

    ErrorCode CheckSource(DirectSource &read) override {
        const auto &source = *read.bucket;
        if (source.offset % CommandBytes() || source.size % CommandBytes())
            return ErrorCode::NOT_SUPPORTED;
        std::lock_guard lock(mutex_);
        if (retained_) return ErrorCode::INTERNAL_ERROR;
        auto file = Open(source);
        if (!file) return file.error();
        read.file = std::move(*file);
        return ErrorCode::OK;
    }

    ErrorCode Map(DirectRead &read, const std::vector<void *> &buffers,
                  const std::vector<size_t> &sizes,
                  const std::vector<size_t> *offsets) override {
        if (buffers.size() != sizes.size() ||
            (offsets && offsets->size() != sizes.size()))
            return ErrorCode::INVALID_PARAMS;
        const auto unit = CommandBytes();
        const auto &source = *read.source->bucket;
        std::lock_guard lock(mutex_);
        if (retained_) return ErrorCode::INTERNAL_ERROR;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (!offsets && read.length == source.size) break;
            auto address = reinterpret_cast<uintptr_t>(buffers[i]);
            const auto offset = offsets ? (*offsets)[i] : read.length;
            if (offset > source.size || offset % unit)
                return ErrorCode::INVALID_PARAMS;
            const size_t available = source.size - offset;
            size_t bytes = offsets ? sizes[i] : std::min(sizes[i], available);
            if (!bytes || bytes > available || bytes % unit || address % unit ||
                sizes[i] > UINTPTR_MAX - address)
                return ErrorCode::INVALID_PARAMS;
            if (bytes > INT_MAX - read.length)
                return ErrorCode::BUFFER_OVERFLOW;
            read.length += bytes;
            auto file_offset = source.offset + offset;
            while (bytes) {
                auto region = FindRegion(address);
                if (region == memory_.end())
                    return ErrorCode::FILE_INVALID_BUFFER;
                const auto available =
                    region->second.size - (address - region->first);
                const auto length = std::min(bytes, available);
                read.slices.push_back(
                    {address, length, file_offset, region->second.generation});
                file_offset += length;
                bytes -= length;
                address += length;
            }
        }
        if (!offsets && read.length < source.size)
            return ErrorCode::BUFFER_OVERFLOW;
        return read.length ? ErrorCode::OK : ErrorCode::INVALID_PARAMS;
    }

    tl::expected<std::shared_ptr<TuttiXferRequest>, ErrorCode> Submit(
        const std::vector<DirectRead> &reads, const std::vector<uint32_t> &qps,
        std::optional<uintptr_t> stream) override {
        if (gpu_ != stream.has_value())
            return tl::unexpected(ErrorCode::NOT_SUPPORTED);
        if (stream && !*stream)
            return tl::unexpected(ErrorCode::INVALID_PARAMS);
        std::vector<tx::queue_manage::QpIndex> bindings;
        for (auto qp : qps) bindings.push_back({0, qp});
        tx::queue_manage::QpList allowed{
            bindings.data(), static_cast<uint32_t>(bindings.size())};
        tx::PrepareOptions options;
        if (!bindings.empty()) options.allowed_qps = &allowed;
        if (gpu_) {
            // One warp per request, at most 32 queues on the single controller.
            options.sqe_capacity = 32;
            options.wait_capacity = 32;
        }
        auto request = std::make_shared<Request>();
        request->reads = reads;
        auto &results = request->results;
        std::vector<tx::IoContextDesc> contexts;
        std::unique_lock lock(mutex_);
        if (retained_ || closed_)
            return tl::unexpected(ErrorCode::INTERNAL_ERROR);
        for (const auto &read : reads) {
            auto before = contexts.size();
            auto status = Append(read, contexts);
            if (status != ErrorCode::OK) contexts.resize(before);
            results.push_back(status == ErrorCode::OK
                                  ? static_cast<int>(read.length)
                                  : static_cast<int>(status));
        }
        if (contexts.empty()) return request;

        auto &path = runtime_->datapath();
        tx::RequestDesc desc;
        desc.initiator = gpu_ ? tx::Initiator::GPU : tx::Initiator::CPU;
        desc.contexts = contexts.data();
        desc.context_count = contexts.size();
        // Allocate bookkeeping before prepare publishes the request slot.
        try {
            for (size_t i = 0; i < reads.size(); ++i) {
                if (results[i] < 0) continue;
                for (const auto &slice : reads[i].slices)
                    active_.emplace(slice.address, slice.address + slice.size);
            }
            auto prepared = path.prepare(desc, options);
            if (!prepared.ok()) {
                Deactivate(*request);
                return tl::unexpected(Translate(prepared.status()));
            }
            request->handle = prepared.value();
            request->prepared = true;
        } catch (...) {
            Deactivate(*request);
            throw;
        }
        lock.unlock();
        tx::LaunchOptions launch;
        if (stream) launch.stream = reinterpret_cast<cudaStream_t>(*stream);
        try {
            request->launched = path.launch(request->handle, launch).ok();
        } catch (...) {
            LOG(ERROR) << "tutti-xfer launch threw, tracking prepared request";
        }
        return request;
    }

    std::optional<std::vector<int>> Query(
        const std::shared_ptr<TuttiXferRequest> &handle) override {
        auto &request = static_cast<Request &>(*handle);
        if (request.retained)
            throw std::runtime_error("tutti-xfer DMA retained");
        if (!request.prepared) return std::move(request.results);
        auto &path = runtime_->datapath();
        bool completed = false;
        try {
            auto status = path.query(request.handle);
            if (!status.ok())
                throw std::runtime_error(status.status().message());
            if (status.value().state == tx::RequestState::IN_FLIGHT)
                return std::nullopt;
            auto released = path.release(request.handle);
            if (!released.ok()) throw std::runtime_error(released.message());
            completed = request.launched &&
                        status.value().state == tx::RequestState::COMPLETED &&
                        status.value().status.ok();
        } catch (...) {
            Retain(handle);
            throw;
        }
        const auto status =
            completed ? FlushGpuWrites() : ErrorCode::FILE_READ_FAIL;
        std::lock_guard lock(mutex_);
        Deactivate(request);
        for (size_t i = 0; i < request.reads.size(); ++i) {
            if (request.results[i] < 0) continue;
            if (status != ErrorCode::OK)
                request.results[i] = static_cast<int>(status);
            else if (std::chrono::steady_clock::now() >=
                     request.reads[i].source->deadline)
                request.results[i] = static_cast<int>(ErrorCode::LEASE_EXPIRED);
        }
        return std::move(request.results);
    }

    void Retain(const std::shared_ptr<TuttiXferRequest> &handle) override {
        std::lock_guard lock(mutex_);
        auto &request = static_cast<Request &>(*handle);
        if (request.retained) return;
        request.retained = true;
        retained_ = shared_from_this();
        retained_requests_.push_back(handle);
        LOG(ERROR)
            << "tutti-xfer DMA state unknown, preserving request resources";
    }

    ErrorCode Close() override {
        std::lock_guard lock(mutex_);
        if (retained_) return ErrorCode::INTERNAL_ERROR;
        for (auto it = memory_.begin(); it != memory_.end();) {
            auto status =
                runtime_->datapath().unregister_memory(it->second.handle);
            if (!status.ok()) return Translate(status);
            it = memory_.erase(it);
        }
        for (auto it = files_.begin(); it != files_.end();) {
            auto status = runtime_->datapath().close_file(it->second->handle);
            if (!status.ok()) return Translate(status);
            it = files_.erase(it);
        }
        if (closed_) return ErrorCode::OK;
        const auto rc = Translate(runtime_->shutdown());
        if (rc == ErrorCode::OK) closed_ = true;
        return rc;
    }

   private:
    void Deactivate(const Request &request) {
        for (size_t i = 0; i < request.reads.size(); ++i) {
            if (request.results[i] < 0) continue;
            for (const auto &slice : request.reads[i].slices)
                active_.erase(slice.address);
        }
    }

    std::map<uintptr_t, Registration>::iterator FindRegion(uintptr_t address) {
        auto next = memory_.upper_bound(address);
        if (next == memory_.begin()) return memory_.end();
        auto region = std::prev(next);
        return address - region->first < region->second.size ? region
                                                             : memory_.end();
    }

    ErrorCode Append(const DirectRead &read,
                     std::vector<tx::IoContextDesc> &contexts) {
        if (!read.source) return ErrorCode::INVALID_PARAMS;
        if (std::chrono::steady_clock::now() >= read.source->deadline)
            return ErrorCode::LEASE_EXPIRED;
        if (!read.source->file->Matches(*read.source->bucket))
            return ErrorCode::INVALID_REPLICA;
        for (const auto &slice : read.slices) {
            auto region = FindRegion(slice.address);
            if (region == memory_.end() ||
                region->second.generation != slice.generation)
                return ErrorCode::FILE_INVALID_BUFFER;
            auto it = active_.lower_bound(slice.address);
            if ((it != active_.end() &&
                 it->first < slice.address + slice.size) ||
                (it != active_.begin() &&
                 std::prev(it)->second > slice.address))
                return ErrorCode::INVALID_PARAMS;
            contexts.push_back({read.source->file->handle,
                                region->second.handle, slice.file_offset,
                                slice.address - region->first, slice.size});
        }
        return ErrorCode::OK;
    }

    ErrorCode FlushGpuWrites() const {
#ifdef TUTTI_USE_CUDA
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess)
            return ErrorCode::NOT_SUPPORTED;
        const int device = runtime_->device_info().accel_id;
        if (cudaSetDevice(device) != cudaSuccess)
            return ErrorCode::NOT_SUPPORTED;
        int ordering = 0;
        auto rc = cudaDeviceGetAttribute(
            &ordering, cudaDevAttrGPUDirectRDMAWritesOrdering, device);
        if (rc == cudaSuccess &&
            ordering >= cudaGPUDirectRDMAWritesOrderingOwner) {
            cudaSetDevice(previous);
            return ErrorCode::OK;
        }
        int flush_options = 0;
        rc = cudaDeviceGetAttribute(
            &flush_options, cudaDevAttrGPUDirectRDMAFlushWritesOptions, device);
        if (rc == cudaSuccess &&
            (flush_options & cudaFlushGPUDirectRDMAWritesOptionHost)) {
            rc = cudaDeviceFlushGPUDirectRDMAWrites(
                cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
                cudaFlushGPUDirectRDMAWritesToOwner);
        } else {
            rc = cudaErrorNotSupported;
        }
        cudaSetDevice(previous);
        return rc == cudaSuccess ? ErrorCode::OK : ErrorCode::NOT_SUPPORTED;
#else
        return ErrorCode::NOT_SUPPORTED;
#endif
    }

    tl::expected<std::shared_ptr<DirectFile>, ErrorCode> Open(
        const BucketReadPlan &source) {
        auto &path = runtime_->datapath();
        auto cached = files_.find(source.path);
        if (cached != files_.end() && cached->second->Matches(source))
            return cached->second;
        if (cached == files_.end() &&
            files_.size() >= runtime_->device_info().max_open_files) {
            cached = std::find_if(files_.begin(), files_.end(),
                                  [](const auto &entry) {
                                      return entry.second.use_count() == 1;
                                  });
            if (cached == files_.end())
                return tl::unexpected(ErrorCode::OBJECT_REPLICA_BUSY);
        }
        if (cached != files_.end()) {
            if (cached->second.use_count() != 1)
                return tl::unexpected(ErrorCode::OBJECT_REPLICA_BUSY);
            auto rc = path.close_file(cached->second->handle);
            if (!rc.ok()) return tl::unexpected(Translate(rc));
            files_.erase(cached);
        }
        auto file = std::make_shared<DirectFile>();
        file->bucket = source.guard.get();
        std::error_code ec;
        auto relative = fs::relative(source.path, root_, ec);
        if (ec || relative.empty() || *relative.begin() == ".." ||
            stat(source.path.c_str(), &file->identity) != 0 ||
            file->identity.st_size < source.guard.get()->data_size)
            return tl::unexpected(ErrorCode::INVALID_REPLICA);
        auto opened =
            path.open_file({relative.string(), tx::FileOpenMode::EXISTING_ONLY,
                            static_cast<uint64_t>(file->identity.st_size)});
        if (!opened.ok()) return tl::unexpected(Translate(opened.status()));
        file->handle = opened.value();
        if (!file->Matches(source)) {
            path.close_file(file->handle);
            return tl::unexpected(ErrorCode::INVALID_REPLICA);
        }
        files_[source.path] = file;
        return file;
    }

    std::unique_ptr<tx::Runtime> runtime_;
    fs::path root_;
    std::mutex mutex_;
    std::map<uintptr_t, Registration> memory_;
    uint64_t generation_ = 0;
    std::map<std::string, std::shared_ptr<DirectFile>> files_;
    std::map<uintptr_t, uintptr_t> active_;
    const bool gpu_;
    std::shared_ptr<Executor> retained_;
    std::vector<std::shared_ptr<TuttiXferRequest>> retained_requests_;
    bool closed_ = false;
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
    if (initiator != "cpu" && initiator != "gpu")
        return tl::unexpected(ErrorCode::INVALID_PARAMS);
#ifdef STORE_USE_TUTTI_XFER
    auto runtime = tx::Runtime::create(config_path);
    if (!runtime.ok()) {
        LOG(ERROR) << "Failed to start tutti-xfer: "
                   << runtime.status().message();
        return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    }
    const auto &info = runtime.value()->device_info();
    const bool supports_initiator =
        initiator == "cpu" ? info.cpu_queue_count : info.gpu_queue_count;
    if (info.controllers.size() != 1 || !supports_initiator ||
        !info.max_contexts_per_request || !info.max_inflight_requests) {
        return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    }
    std::error_code ec;
    auto root = fs::canonical(info.controllers.front().view_path, ec);
    if (ec) return tl::unexpected(ErrorCode::NOT_SUPPORTED);
    return std::make_shared<Executor>(std::move(runtime).value(), root,
                                      initiator == "gpu");
#else
    return tl::unexpected(ErrorCode::NOT_SUPPORTED);
#endif
}
}  // namespace mooncake
