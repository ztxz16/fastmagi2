#pragma once
#include <algorithm>
#include <cstddef>

namespace magi::stream {
constexpr size_t MiB = 1ULL << 20, GiB = 1024 * MiB;
constexpr size_t reserve = 16 * GiB;

// Available memory already excludes non-reclaimable allocations. Keep headroom
// for the OS, driver and execution workspaces even with an explicit cap.
inline size_t cacheBudget(size_t available, int limitGiB, int steps) {
    if (steps < 2 || available <= reserve)
        return 0;
    size_t budget = available - reserve;
    return limitGiB < 0 ? budget : std::min(budget, size_t(limitGiB) * GiB);
}

// Divide a single request-wide budget among the streamed (layer, GPU) pairs.
// Round the partial bank down to a whole W1 expert so disk runs stay contiguous.
inline size_t perBank(size_t budget, size_t count, size_t bytes) {
    if (!count)
        return 0;
    size_t share = budget / count;
    return share >= bytes ? bytes : share / MiB * MiB;
}

inline bool resident(int layer, int cached, int layers) {
    return (layer + 1) * cached / layers != layer * cached / layers;
}

// The first pass contains full reads only. Compare two queue depths on
// alternating banks, ignoring the first (cold) one. No separate disk probe.
struct ReadDepth {
    int samples = 0;
    double small = 0, large = 0;
    int width(int max) const {
        if (samples < 9)
            return samples % 2 ? max / 2 : max;
        return small < large * 0.98 ? max / 2 : max;
    }
    void observe(double seconds) {
        if (samples > 0 && samples < 9)
            (samples % 2 ? small : large) += seconds;
        if (samples < 9)
            ++samples;
    }
};
} // namespace magi::stream
