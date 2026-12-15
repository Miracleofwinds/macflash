#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace macflash {

struct MemorySnapshot {
    uint64_t phys_footprint_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t compressed_bytes = 0;
    uint64_t swap_used_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t gpu_allocated_bytes = 0;
    uint64_t gpu_recommended_max_bytes = 0;
};

struct LatencyStats {
    double min_us = 0.0;
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

class ScopedTimer {
public:
    ScopedTimer() : start_(std::chrono::steady_clock::now()) {}
    double elapsed_us() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(now - start_).count();
    }
    double elapsed_ms() const { return elapsed_us() / 1000.0; }
    void reset() { start_ = std::chrono::steady_clock::now(); }

private:
    std::chrono::steady_clock::time_point start_;
};

// Pass (__bridge void*)device from Objective-C++, or nullptr if no Metal device.
MemorySnapshot capture_memory_snapshot(void* mtl_device = nullptr);

void print_memory_snapshot(const std::string& label, const MemorySnapshot& snap);
void print_memory_delta(const std::string& label,
                        const MemorySnapshot& before,
                        const MemorySnapshot& after);

LatencyStats compute_latency_stats(std::vector<double> samples_us);

} // namespace macflash
