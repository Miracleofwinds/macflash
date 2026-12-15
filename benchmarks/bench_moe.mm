#include "macflash/expert_cache.h"
#include "macflash/moe_metal.h"
#include "macflash/telemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace macflash;

namespace {

void fill_random_q4_expert(std::mt19937& rng, BlockQ4_0* dst) {
    std::normal_distribution<float> dist(0.0f, 0.08f);
    std::vector<float> tmp(32 * 1024);
    size_t total_elems = static_cast<size_t>(kQwen4BlocksPerExpert) * 32;
    size_t done = 0;
    while (done < total_elems) {
        size_t chunk = std::min(tmp.size(), total_elems - done);
        for (size_t i = 0; i < chunk; ++i) tmp[i] = dist(rng);
        quantize_matrix_q4_0(tmp.data(), chunk, dst + (done / 32));
        done += chunk;
    }
}

bool verify_moe_mode(id<MTLDevice> device,
                     id<MTLCommandQueue> queue,
                     MoEQ4MetalRunner& runner,
                     uint32_t num_steps) {
    constexpr uint32_t kActiveK = 8;
    constexpr uint32_t kHotSlots = 6;
    constexpr uint32_t kColdSlots = 4;

    std::mt19937 rng(1234 + num_steps);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);

    std::vector<float> x(static_cast<size_t>(num_steps) * kQwen4HiddenSize);
    for (float& v : x) v = x_dist(rng);

    std::vector<BlockQ4_0> hot_host(static_cast<size_t>(kHotSlots) * kQwen4BlocksPerExpert);
    std::vector<BlockQ4_0> cold_host(static_cast<size_t>(kColdSlots) * kQwen4BlocksPerExpert);
    for (uint32_t s = 0; s < kHotSlots; ++s) {
        fill_random_q4_expert(rng, hot_host.data() + static_cast<size_t>(s) * kQwen4BlocksPerExpert);
    }
    for (uint32_t s = 0; s < kColdSlots; ++s) {
        fill_random_q4_expert(rng, cold_host.data() + static_cast<size_t>(s) * kQwen4BlocksPerExpert);
    }

    // Mix 5 hot experts + 3 cold experts to verify zero-copy hot+cold indexing
    ExpertLoc locs[kActiveK] = {
        {0, 0, 0.22f, 0},
        {1, 0, 0.18f, 0},
        {0, 2, 0.15f, 0},
        {0, 5, 0.13f, 0},
        {1, 2, 0.11f, 0},
        {0, 1, 0.09f, 0},
        {1, 3, 0.07f, 0},
        {0, 4, 0.05f, 0},
    };

    std::vector<float> y_ref;
    moe_q4_cpu_fp64_ref(kActiveK, num_steps, x, hot_host.data(), cold_host.data(), locs, y_ref);

    id<MTLBuffer> x_buf = [device newBufferWithLength:x.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    std::memcpy([x_buf contents], x.data(), x.size() * sizeof(float));

    id<MTLBuffer> hot_buf = [device newBufferWithLength:hot_host.size() * sizeof(BlockQ4_0)
                                                options:MTLResourceStorageModeShared];
    std::memcpy([hot_buf contents], hot_host.data(), hot_host.size() * sizeof(BlockQ4_0));

    id<MTLBuffer> cold_buf = [device newBufferWithLength:cold_host.size() * sizeof(BlockQ4_0)
                                                 options:MTLResourceStorageModeShared];
    std::memcpy([cold_buf contents], cold_host.data(), cold_host.size() * sizeof(BlockQ4_0));

    id<MTLBuffer> locs_buf = [device newBufferWithLength:sizeof(locs)
                                                 options:MTLResourceStorageModeShared];
    std::memcpy([locs_buf contents], locs, sizeof(locs));

    id<MTLBuffer> y_unfused = [device newBufferWithLength:y_ref.size() * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_fused = [device newBufferWithLength:y_ref.size() * sizeof(float)
                                                options:MTLResourceStorageModeShared];

    {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        runner.encode_unfused((__bridge void*)cmd,
                              (__bridge void*)x_buf,
                              (__bridge void*)hot_buf,
                              (__bridge void*)cold_buf,
                              locs,
                              (__bridge void*)locs_buf,
                              0,
                              (__bridge void*)y_unfused,
                              kActiveK,
                              num_steps);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        runner.encode_fused((__bridge void*)cmd,
                            (__bridge void*)x_buf,
                            (__bridge void*)hot_buf,
                            (__bridge void*)cold_buf,
                            (__bridge void*)locs_buf,
                            0,
                            (__bridge void*)y_fused,
                            kActiveK,
                            num_steps);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    auto max_diff = [](const float* a, const float* b, size_t n) {
        float m = 0.0f;
        for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };

    float err_unfused = max_diff(static_cast<const float*>([y_unfused contents]), y_ref.data(), y_ref.size());
    float err_fused = max_diff(static_cast<const float*>([y_fused contents]), y_ref.data(), y_ref.size());

    constexpr float kTol = 1e-3f;
    bool pass = (err_unfused < kTol && err_fused < kTol);
    std::printf("  [Verify Top-8 Q4_0 MoE (5 hot + 3 cold) T=%u] Unfused max_err=%.2e | Fused max_err=%.2e -> %s\n",
                num_steps, err_unfused, err_fused, pass ? "PASS" : "FAIL");
    return pass;
}

void test_aged_lfu_cache() {
    // Simulate Qwen4-35B-A3B 40 layers x 256 experts = 10,240 experts with 7,300 GPU slots (71.3%, 24 GB Mac Q4 budget)
    constexpr uint32_t kLayers = 40;
    constexpr uint32_t kExperts = 256;
    constexpr uint32_t kTotalSlots = kLayers * kExperts; // 10,240
    constexpr uint32_t kGpuSlots = 7300;                 // ~12.3 GiB hot GPU pool

    AgedLFUExpertCache cache(kGpuSlots, 256);

    // Pre-pin top-182 most popular experts per layer (~71% = 7,280 slots)
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < 182; ++e) {
            cache.pin_initial(l, e, 16);
        }
    }

    // Build heavy-tailed Zipf routing distribution (s=1.15, typical for MoE routing on coding/chat)
    std::vector<double> cdf(kExperts);
    double sum = 0.0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        sum += 1.0 / std::pow(static_cast<double>(e + 1), 1.15);
        cdf[e] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::mt19937_64 rng(999);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    float weights[kQwen4TopK] = {0.25f, 0.18f, 0.15f, 0.12f, 0.10f, 0.08f, 0.07f, 0.05f};
    ExpertLoc locs[kQwen4TopK];
    std::vector<ReadRequest> reqs;

    constexpr uint32_t kTokens = 500;
    for (uint32_t tok = 0; tok < kTokens; ++tok) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            uint32_t eids[kQwen4TopK];
            for (uint32_t k = 0; k < kQwen4TopK; ++k) {
                // Sample unique Top-8 expert IDs
                while (true) {
                    auto it = std::lower_bound(cdf.begin(), cdf.end(), u(rng));
                    uint32_t eid = static_cast<uint32_t>(std::min<size_t>(
                        std::distance(cdf.begin(), it), kExperts - 1));
                    bool dup = false;
                    for (uint32_t j = 0; j < k; ++j) if (eids[j] == eid) dup = true;
                    if (!dup) { eids[k] = eid; break; }
                }
            }
            reqs.clear();
            cache.resolve_layer_experts(
                l, eids, weights, locs, reqs,
                [](uint32_t layer, uint32_t eid) {
                    return static_cast<uint64_t>(layer * kExperts + eid) * kQwen4ExpertQ4Bytes;
                },
                true);
        }
        cache.on_token_step();
    }

    std::printf("\n--- Aged-LFU Expert Cache Simulation (40L x 256E = %u total, %u GPU slots = %.1f%%) ---\n",
                kTotalSlots, kGpuSlots, 100.0 * kGpuSlots / kTotalSlots);
    std::printf("  500 Zipf tokens (160,000 expert lookups) | Hit Rate: %.2f%% | Avg Cold Experts/40L step: %.1f (%.1f MiB SSD)\n",
                cache.hit_rate_pct(),
                static_cast<double>(cache.misses()) / kTokens,
                (static_cast<double>(cache.misses()) / kTokens) * (kQwen4ExpertQ4Bytes / (1024.0 * 1024.0)));
}

void bench_moe_40layers(id<MTLDevice> device,
                        id<MTLCommandQueue> queue,
                        MoEQ4MetalRunner& runner,
                        uint32_t num_steps) {
    constexpr uint32_t kNumLayers = 40;
    constexpr uint32_t kActiveK = 8;
    constexpr uint32_t kPoolExperts = 256; // 256 * 1.6875 MiB = 432 MiB (>13x M4 Pro SLC!)
    constexpr uint32_t kWarmup = 5;
    constexpr uint32_t kIters = 25;

    const size_t pool_bytes = static_cast<size_t>(kPoolExperts) * kQwen4ExpertQ4Bytes;
    id<MTLBuffer> hot_pool = [device newBufferWithLength:pool_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> cold_stage = [device newBufferWithLength:8 * kQwen4ExpertQ4Bytes options:MTLResourceStorageModeShared];

    // Fast deterministic Q4_0 initialization (valid finite fp16 scale + non-zero nibbles)
    BlockQ4_0* blocks = static_cast<BlockQ4_0*>([hot_pool contents]);
    size_t total_blocks = pool_bytes / sizeof(BlockQ4_0);
    uint16_t scale_half = 0x2C00; // fp16 ~0.0625
    for (size_t i = 0; i < total_blocks; ++i) {
        blocks[i].d = scale_half;
        std::memset(blocks[i].qs, static_cast<int>((i & 0x7F) | 0x11), 16);
    }

    id<MTLBuffer> x_buf = [device newBufferWithLength:num_steps * kQwen4HiddenSize * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buf = [device newBufferWithLength:num_steps * kQwen4HiddenSize * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    float* xp = static_cast<float*>([x_buf contents]);
    for (size_t i = 0; i < num_steps * kQwen4HiddenSize; ++i) xp[i] = 0.25f;

    // Distinct expert slots per layer (cycling across all 256 experts = 432 MiB to defeat L2/SLC)
    std::vector<ExpertLoc> all_locs(kNumLayers * kActiveK);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        for (uint32_t k = 0; k < kActiveK; ++k) {
            uint32_t slot = (l * kActiveK + k) % kPoolExperts;
            all_locs[l * kActiveK + k] = ExpertLoc{0u, slot, 0.125f, 0u};
        }
    }
    id<MTLBuffer> locs_buf = [device newBufferWithLength:all_locs.size() * sizeof(ExpertLoc)
                                                 options:MTLResourceStorageModeShared];
    std::memcpy([locs_buf contents], all_locs.data(), all_locs.size() * sizeof(ExpertLoc));

    auto run = [&](bool fused) -> LatencyStats {
        std::vector<double> us;
        us.reserve(kIters);
        for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
            @autoreleasepool {
                ScopedTimer tm;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    size_t loc_off = l * kActiveK * sizeof(ExpertLoc);
                    if (fused) {
                        runner.encode_fused((__bridge void*)cmd,
                                            (__bridge void*)x_buf,
                                            (__bridge void*)hot_pool,
                                            (__bridge void*)cold_stage,
                                            (__bridge void*)locs_buf,
                                            loc_off,
                                            (__bridge void*)y_buf,
                                            kActiveK,
                                            num_steps);
                    } else {
                        // Use layer 0's locs buffer offset for unfused single-layer helper
                        runner.encode_unfused((__bridge void*)cmd,
                                              (__bridge void*)x_buf,
                                              (__bridge void*)hot_pool,
                                              (__bridge void*)cold_stage,
                                              all_locs.data() + l * kActiveK,
                                              (__bridge void*)locs_buf,
                                              loc_off,
                                              (__bridge void*)y_buf,
                                              kActiveK,
                                              num_steps);
                    }
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                if (it >= kWarmup) us.push_back(tm.elapsed_us());
            }
        }
        return compute_latency_stats(us);
    };

    LatencyStats st_unfused = run(false);
    LatencyStats st_fused = run(true);

    // 40 layers * 8 experts * 1.6875 MiB = 540 MiB of Q4_0 weights read per step
    const double weight_bytes = static_cast<double>(kNumLayers) * kActiveK * kQwen4ExpertQ4Bytes;
    double fused_bw = (weight_bytes / (st_fused.p50_us * 1e-6)) / 1e9;
    double unfused_bw = (weight_bytes / (st_unfused.p50_us * 1e-6)) / 1e9;
    double speedup = st_unfused.p50_us / st_fused.p50_us;

    std::printf("\n--- 40-Layer Qwen4-35B-A3B Top-8 Q4_0 MoE Benchmark (T=%u%s, 540 MiB active weights) ---\n",
                num_steps, num_steps > 1 ? " MTP-4 Verify" : " Decode");
    std::printf("  Unfused (40 dispatches/tok/L) | p50: %6.3f ms | p99: %6.3f ms | %5.1f GB/s | %.3f ms/tok\n",
                st_unfused.p50_us / 1000.0, st_unfused.p99_us / 1000.0, unfused_bw,
                (st_unfused.p50_us / 1000.0) / num_steps);
    std::printf("  Fused   (2 dispatches/layer)  | p50: %6.3f ms | p99: %6.3f ms | %5.1f GB/s | %.3f ms/tok\n",
                st_fused.p50_us / 1000.0, st_fused.p99_us / 1000.0, fused_bw,
                (st_fused.p50_us / 1000.0) / num_steps);
    std::printf("  Speedup: %.2fx | Peak LPDDR5X Utilization: %.1f%% (of 273 GB/s)\n",
                speedup, 100.0 * fused_bw / 273.0);
}

} // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "ERROR: MTLCreateSystemDefaultDevice() returned nil. Run with Metal GPU access.\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        std::printf("=== MacFlash Qwen4-35B-A3B Q4_0 MoE Metal Kernel Benchmark (bench_moe) ===\n");
        std::printf("Device: %s | Exact Config: hidden=2048, inter=512, 256 experts Top-8 (1.6875 MiB/expert)\n\n",
                    [[device name] UTF8String]);

        MoEQ4MetalRunner runner;
        if (!runner.init((__bridge void*)device, "shaders/moe_q4.metal", 16, 4)) return 1;

        if (!verify_moe_mode(device, queue, runner, 1) ||
            !verify_moe_mode(device, queue, runner, 4)) {
            std::fprintf(stderr, "ERROR: MoE Q4_0 numerical verification FAILED!\n");
            return 1;
        }

        MemorySnapshot m0 = capture_memory_snapshot((__bridge void*)device);
        bench_moe_40layers(device, queue, runner, 1);
        bench_moe_40layers(device, queue, runner, 4);
        MemorySnapshot m1 = capture_memory_snapshot((__bridge void*)device);

        test_aged_lfu_cache();

        std::printf("\n");
        print_memory_delta("bench_moe", m0, m1);
        std::printf("Overall MoE Q4_0 Verification: PASS\n");
        return 0;
    }
}
