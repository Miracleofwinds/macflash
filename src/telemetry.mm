#include "macflash/telemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mach/mach.h>
#include <numeric>
#include <sys/sysctl.h>

namespace macflash {

MemorySnapshot capture_memory_snapshot(void* mtl_device) {
    MemorySnapshot snap{};

    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        snap.phys_footprint_bytes = static_cast<uint64_t>(vm_info.phys_footprint);
        snap.resident_bytes = static_cast<uint64_t>(vm_info.resident_size);
        snap.compressed_bytes = static_cast<uint64_t>(vm_info.compressed);
    }

    struct xsw_usage xsw{};
    size_t len = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &len, nullptr, 0) == 0) {
        snap.swap_used_bytes = static_cast<uint64_t>(xsw.xsu_used);
        snap.swap_total_bytes = static_cast<uint64_t>(xsw.xsu_total);
    }

    if (mtl_device != nullptr) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
            snap.gpu_allocated_bytes = static_cast<uint64_t>([dev currentAllocatedSize]);
            snap.gpu_recommended_max_bytes = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
        }
    }

    return snap;
}

static double to_mb(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

static double to_mb_signed(int64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void print_memory_snapshot(const std::string& label, const MemorySnapshot& snap) {
    std::printf(
        "[MEM] %-28s | phys_footprint: %8.2f MiB | resident: %8.2f MiB | "
        "gpu_alloc: %8.2f / %.0f MiB | sys_swap: %8.2f / %.0f MiB\n",
        label.c_str(),
        to_mb(snap.phys_footprint_bytes),
        to_mb(snap.resident_bytes),
        to_mb(snap.gpu_allocated_bytes),
        to_mb(snap.gpu_recommended_max_bytes),
        to_mb(snap.swap_used_bytes),
        to_mb(snap.swap_total_bytes));
}

void print_memory_delta(const std::string& label,
                        const MemorySnapshot& before,
                        const MemorySnapshot& after) {
    int64_t d_phys = static_cast<int64_t>(after.phys_footprint_bytes) -
                     static_cast<int64_t>(before.phys_footprint_bytes);
    int64_t d_res = static_cast<int64_t>(after.resident_bytes) -
                    static_cast<int64_t>(before.resident_bytes);
    int64_t d_gpu = static_cast<int64_t>(after.gpu_allocated_bytes) -
                    static_cast<int64_t>(before.gpu_allocated_bytes);
    int64_t d_swap = static_cast<int64_t>(after.swap_used_bytes) -
                     static_cast<int64_t>(before.swap_used_bytes);

    std::printf(
        "[DELTA] %-26s | d_phys: %+8.2f MiB (end %.2f) | d_res: %+8.2f MiB | "
        "d_gpu: %+8.2f MiB | d_swap: %+8.2f MiB\n",
        label.c_str(),
        to_mb_signed(d_phys),
        to_mb(after.phys_footprint_bytes),
        to_mb_signed(d_res),
        to_mb_signed(d_gpu),
        to_mb_signed(d_swap));
}

LatencyStats compute_latency_stats(std::vector<double> samples_us) {
    LatencyStats s{};
    if (samples_us.empty()) {
        return s;
    }
    std::sort(samples_us.begin(), samples_us.end());
    size_t n = samples_us.size();
    s.min_us = samples_us.front();
    s.max_us = samples_us.back();
    double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    s.mean_us = sum / static_cast<double>(n);

    auto pct = [&](double p) -> double {
        double idx = p * static_cast<double>(n - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        double frac = idx - static_cast<double>(lo);
        return samples_us[lo] * (1.0 - frac) + samples_us[hi] * frac;
    };
    s.p50_us = pct(0.50);
    s.p95_us = pct(0.95);
    s.p99_us = pct(0.99);
    return s;
}

} // namespace macflash
