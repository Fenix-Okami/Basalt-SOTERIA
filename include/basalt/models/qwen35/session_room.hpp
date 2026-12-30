#pragma once

#include <cstdint>
#include <string>
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::qwen35 {

constexpr uint64_t kStartMargin = 512ull << 20;
/// Kept beside it for routed experts where the driver pages device memory: it lowers what the process may still allocate
/// as the card fills, which the free memory read before the load does not show.
constexpr uint64_t kPagedMargin = 512ull << 20;

/// Keep only whole layers on the device, counting the allocator's last partial page. Layers left in RAM are read through a
/// stage of `stage` bytes on the device, which then stays free beside `keep`.
constexpr int resident_expert_layers(int layers, uint64_t bytes, uint64_t free, uint64_t keep, uint64_t stage) {
    const auto fit = [&](uint64_t taken) {
        int n = bytes && free > taken ? layers : 0;
        while (n > 0 && core::cuda_malloc_bytes(bytes * (uint64_t) n) > free - taken) --n;
        return n;
    };
    return fit(keep) == layers ? layers : fit(keep + stage);
}

/// How many experts of `bytes` bytes, at most `experts`, each of `layers` layers keeps on the device beside `keep`.
constexpr int kept_experts(int layers, int experts, uint64_t bytes, uint64_t free, uint64_t keep) {
    int n = bytes && free > keep ? experts : 0;
    while (n > 0 && core::cuda_malloc_bytes(bytes * (uint64_t) layers * (uint64_t) n) > free - keep) --n;
    return n;
}

inline std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free) {
    constexpr uint64_t margin = kStartMargin;
    const uint64_t total = need + reserve + margin;
    if (total <= free) return {};
    const auto mib = [](uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20); };
    return "qwen35: " + std::to_string(sessions) + " slot(s) at context " + std::to_string(context) +
           " need " + mib(need) + " MiB plus " + mib(reserve) + " MiB reserve and " + mib(margin) +
           " MiB startup margin (" + mib(total - free) + " MiB short). Free VRAM or lower --max-context" +
           (sessions > 1 ? " or --max-running" : "");
}

}  // namespace basalt::models::qwen35
