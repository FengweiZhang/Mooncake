#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>
#include <ylt/util/tl/expected.hpp>

#include "types.h"

namespace mooncake {

struct BucketReadPlan;
struct DirectFile;
class TuttiXferExecutor;

struct DirectSlice {
    uintptr_t address;
    size_t size;
    uint64_t file_offset;
    uint64_t generation;
};

struct DirectRead {
    std::shared_ptr<BucketReadPlan> source;
    std::chrono::steady_clock::time_point deadline;
    std::shared_ptr<DirectFile> file;
    std::vector<DirectSlice> slices;
};

class GetBatch {
   public:
    const std::vector<size_t> &Indices() const { return indices_; }

   private:
    friend class RealClient;
    std::weak_ptr<TuttiXferExecutor> owner_;
    std::atomic<bool> submitted_{false};
    std::vector<size_t> indices_;
    std::vector<DirectRead> reads_;
};

struct GetPlan {
    std::vector<std::shared_ptr<GetBatch>> batches;
    std::map<size_t, int> errors;
};

// Keep the optional runtime and its device headers out of Store's public ABI.
class TuttiXferExecutor {
   public:
    static tl::expected<std::shared_ptr<TuttiXferExecutor>, ErrorCode> Create(
        const std::string &mode, const std::string &config_path,
        const std::string &initiator);
    virtual ~TuttiXferExecutor() = default;
    virtual bool OwnsDirectory(const std::string &path) const = 0;
    virtual tl::expected<void, ErrorCode> Register(void *base, size_t size) = 0;
    virtual tl::expected<void, ErrorCode> Unregister(void *base) = 0;
    virtual size_t MaxContexts() const = 0;
    virtual ErrorCode Map(DirectRead &read, const std::vector<void *> &buffers,
                          const std::vector<size_t> &sizes) = 0;
    // Only an unstarted request may return BUSY and retain its plan for retry.
    virtual ErrorCode Execute(const std::vector<DirectRead> &reads,
                              const std::vector<uint32_t> &qps,
                              std::vector<int> &results) = 0;
    virtual ErrorCode Close() = 0;
};

}  // namespace mooncake
