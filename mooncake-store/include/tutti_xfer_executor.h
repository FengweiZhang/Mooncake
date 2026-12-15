#pragma once

#include <memory>
#include <ylt/util/tl/expected.hpp>

#include "types.h"

namespace mooncake {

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
    virtual ErrorCode Close() = 0;
};

}  // namespace mooncake
