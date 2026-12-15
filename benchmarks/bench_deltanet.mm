#include "macflash/deltanet_metal.h"
#include "macflash/telemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace macflash;

namespace {

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool verify_deltanet_mode(id<MTLDevice> device,
                          id<MTLCommandQueue> queue,
                          DeltaNetMetalRunner& runner,
                          const DeltaNetConfig& cfg,
                          uint32_t num_steps) {
    std::mt19937 rng(42 + num_steps);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    std::uniform_real_distribution<float> g_dist(-0.5f, -0.01f);
    std::uniform_real_distribution<float> beta_dist(0.05f, 0.95f);

    const size_t state_elems = static_cast<size_t>(cfg.num_v_heads) * cfg.dv * cfg.dk;
    const size_t qk_elems = static_cast<size_t>(num_steps) * cfg.num_k_heads * cfg.dk;
    const size_t vz_elems = static_cast<size_t>(num_steps) * cfg.num_v_heads * cfg.dv;
    const size_t gb_elems = static_cast<size_t>(num_steps) * cfg.num_v_heads;

    std::vector<float> s_init(state_elems), q(qk_elems), k(qk_elems),
        v(vz_elems), z(vz_elems), g(gb_elems), beta(gb_elems);
    for (float& x : s_init) x = norm(rng) * 0.2f;
    for (float& x : q) x = norm(rng);
    for (float& x : k) x = norm(rng);
    for (float& x : v) x = norm(rng);
    for (float& x : z) x = norm(rng);
    for (float& x : g) x = g_dist(rng);
    for (float& x : beta) x = beta_dist(rng);

    // CPU FP64 Reference
    std::vector<float> s_ref = s_init;
    std::vector<float> y_ref;
    deltanet_cpu_fp64_ref(cfg, num_steps, s_ref, q, k, v, z, g, beta, y_ref);

    auto make_buf = [&](const std::vector<float>& vec) -> id<MTLBuffer> {
        id<MTLBuffer> b = [device newBufferWithLength:vec.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
        std::memcpy([b contents], vec.data(), vec.size() * sizeof(float));
        return b;
    };

    id<MTLBuffer> q_buf = make_buf(q);
    id<MTLBuffer> k_buf = make_buf(k);
    id<MTLBuffer> v_buf = make_buf(v);
    id<MTLBuffer> z_buf = make_buf(z);
    id<MTLBuffer> g_buf = make_buf(g);
    id<MTLBuffer> b_buf = make_buf(beta);

    // 1. Unfused Metal
    id<MTLBuffer> s_unfused = make_buf(s_init);
    id<MTLBuffer> y_unfused = [device newBufferWithLength:vz_elems * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        runner.encode_unfused((__bridge void*)cmd,
                              (__bridge void*)s_unfused,
                              (__bridge void*)q_buf, (__bridge void*)k_buf,
                              (__bridge void*)v_buf, (__bridge void*)z_buf,
                              (__bridge void*)g_buf, (__bridge void*)b_buf,
                              (__bridge void*)y_unfused, num_steps);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    float err_y_unfused = max_abs_diff(static_cast<const float*>([y_unfused contents]),
                                       y_ref.data(), y_ref.size());
    float err_s_unfused = max_abs_diff(static_cast<const float*>([s_unfused contents]),
                                       s_ref.data(), s_ref.size());

    // 2. Fused Metal
    id<MTLBuffer> s_fused = make_buf(s_init);
    id<MTLBuffer> y_fused = [device newBufferWithLength:vz_elems * sizeof(float)
                                                options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        runner.encode_fused((__bridge void*)cmd,
                            (__bridge void*)s_fused,
                            (__bridge void*)q_buf, (__bridge void*)k_buf,
                            (__bridge void*)v_buf, (__bridge void*)z_buf,
                            (__bridge void*)g_buf, (__bridge void*)b_buf,
                            (__bridge void*)y_fused, num_steps);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    float err_y_fused = max_abs_diff(static_cast<const float*>([y_fused contents]),
                                     y_ref.data(), y_ref.size());
    float err_s_fused = max_abs_diff(static_cast<const float*>([s_fused contents]),
                                     s_ref.data(), s_ref.size());

    // 3. Fused Metal FP16-State / FP32-Compute (-50% State RAM & BW)
    std::vector<__fp16> s_init_f16(state_elems);
    std::vector<float> s_ref_f16init(state_elems);
    for (size_t i = 0; i < state_elems; ++i) {
        s_init_f16[i] = static_cast<__fp16>(s_init[i]);
        s_ref_f16init[i] = static_cast<float>(s_init_f16[i]);
    }
    std::vector<float> y_ref_f16init;
    deltanet_cpu_fp64_ref(cfg, num_steps, s_ref_f16init, q, k, v, z, g, beta, y_ref_f16init);

    id<MTLBuffer> s_fused_f16 = [device newBufferWithLength:state_elems * sizeof(__fp16)
                                                    options:MTLResourceStorageModeShared];
    std::memcpy([s_fused_f16 contents], s_init_f16.data(), state_elems * sizeof(__fp16));
    id<MTLBuffer> y_fused_f16 = [device newBufferWithLength:vz_elems * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        runner.encode_fused_f16state((__bridge void*)cmd,
                                     (__bridge void*)s_fused_f16,
                                     (__bridge void*)q_buf, (__bridge void*)k_buf,
                                     (__bridge void*)v_buf, (__bridge void*)z_buf,
                                     (__bridge void*)g_buf, (__bridge void*)b_buf,
                                     (__bridge void*)y_fused_f16, num_steps);
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    float err_y_f16 = max_abs_diff(static_cast<const float*>([y_fused_f16 contents]),
                                   y_ref_f16init.data(), y_ref_f16init.size());
    const __fp16* sf16_out = static_cast<const __fp16*>([s_fused_f16 contents]);
    float err_s_f16 = 0.0f;
    for (size_t i = 0; i < state_elems; ++i) {
        err_s_f16 = std::max(err_s_f16, std::fabs(static_cast<float>(sf16_out[i]) - s_ref_f16init[i]));
    }

    constexpr float kTol = 1e-4f;
    constexpr float kTolF16 = 1e-3f;
    bool pass = (err_y_unfused < kTol && err_s_unfused < kTol &&
                 err_y_fused < kTol && err_s_fused < kTol &&
                 err_y_f16 < kTol && err_s_f16 < kTolF16);

    std::printf("  [Verify T=%u] Unfused err(y)=%.2e err(S)=%.2e | "
                "Fused-F32 err(y)=%.2e err(S)=%.2e | "
                "Fused-F16S err(y)=%.2e err(S)=%.2e -> %s\n",
                num_steps, err_y_unfused, err_s_unfused,
                err_y_fused, err_s_fused, err_y_f16, err_s_f16,
                pass ? "PASS" : "FAIL");
    return pass;
}

void bench_deltanet_30layers(id<MTLDevice> device,
                             id<MTLCommandQueue> queue,
                             DeltaNetMetalRunner& runner,
                             const DeltaNetConfig& cfg,
                             uint32_t num_steps) {
    constexpr uint32_t kNumLayers = 30; // Qwen4-35B-A3B has 30 Gated DeltaNet layers
    constexpr uint32_t kWarmup = 10;
    constexpr uint32_t kIters = 50;

    const size_t state_bytes = static_cast<size_t>(cfg.num_v_heads) * cfg.dv * cfg.dk * sizeof(float);
    const size_t qk_bytes = static_cast<size_t>(num_steps) * cfg.num_k_heads * cfg.dk * sizeof(float);
    const size_t vz_bytes = static_cast<size_t>(num_steps) * cfg.num_v_heads * cfg.dv * sizeof(float);
    const size_t gb_bytes = static_cast<size_t>(num_steps) * cfg.num_v_heads * sizeof(float);

    // Allocate 30 distinct layer states (FP32 = 90 MiB, FP16 = 45 MiB)
    std::vector<id<MTLBuffer>> states(kNumLayers);
    std::vector<id<MTLBuffer>> states_f16(kNumLayers);
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        states[l] = [device newBufferWithLength:state_bytes options:MTLResourceStorageModePrivate];
        states_f16[l] = [device newBufferWithLength:state_bytes / 2 options:MTLResourceStorageModePrivate];
    }

    id<MTLBuffer> q_buf = [device newBufferWithLength:qk_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_buf = [device newBufferWithLength:qk_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_buf = [device newBufferWithLength:vz_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> z_buf = [device newBufferWithLength:vz_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> g_buf = [device newBufferWithLength:gb_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_buf = [device newBufferWithLength:gb_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buf = [device newBufferWithLength:vz_bytes options:MTLResourceStorageModeShared];

    // Initialize inputs to valid finite numbers so exp/rsqrt never see NaN/Inf
    auto fill_val = [](id<MTLBuffer> buf, float val) {
        float* p = static_cast<float*>([buf contents]);
        size_t n = [buf length] / sizeof(float);
        for (size_t i = 0; i < n; ++i) p[i] = val;
    };
    fill_val(q_buf, 0.25f);
    fill_val(k_buf, 0.25f);
    fill_val(v_buf, 0.1f);
    fill_val(z_buf, 0.5f);
    fill_val(g_buf, -0.1f);
    fill_val(b_buf, 0.2f);

    auto run_bench = [&](int mode) -> LatencyStats {
        std::vector<double> samples_us;
        samples_us.reserve(kIters);
        for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
            @autoreleasepool {
                ScopedTimer tm;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    if (mode == 2) {
                        runner.encode_fused_f16state((__bridge void*)cmd,
                                                     (__bridge void*)states_f16[l],
                                                     (__bridge void*)q_buf, (__bridge void*)k_buf,
                                                     (__bridge void*)v_buf, (__bridge void*)z_buf,
                                                     (__bridge void*)g_buf, (__bridge void*)b_buf,
                                                     (__bridge void*)y_buf, num_steps);
                    } else if (mode == 1) {
                        runner.encode_fused((__bridge void*)cmd,
                                            (__bridge void*)states[l],
                                            (__bridge void*)q_buf, (__bridge void*)k_buf,
                                            (__bridge void*)v_buf, (__bridge void*)z_buf,
                                            (__bridge void*)g_buf, (__bridge void*)b_buf,
                                            (__bridge void*)y_buf, num_steps);
                    } else {
                        runner.encode_unfused((__bridge void*)cmd,
                                              (__bridge void*)states[l],
                                              (__bridge void*)q_buf, (__bridge void*)k_buf,
                                              (__bridge void*)v_buf, (__bridge void*)z_buf,
                                              (__bridge void*)g_buf, (__bridge void*)b_buf,
                                              (__bridge void*)y_buf, num_steps);
                    }
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                if (it >= kWarmup) {
                    samples_us.push_back(tm.elapsed_us());
                }
            }
        }
        return compute_latency_stats(samples_us);
    };

    LatencyStats st_unfused = run_bench(0);
    LatencyStats st_fused = run_bench(1);
    LatencyStats st_fused_f16 = run_bench(2);

    double min_state_traffic_bytes = 2.0 * static_cast<double>(kNumLayers) * static_cast<double>(state_bytes);
    double fused_eff_bw = (min_state_traffic_bytes / (st_fused.p50_us * 1e-6)) / 1e9;
    double f16_eff_bw = ((min_state_traffic_bytes * 0.5) / (st_fused_f16.p50_us * 1e-6)) / 1e9;
    double speedup = st_unfused.p50_us / st_fused.p50_us;
    double speedup_f16 = st_unfused.p50_us / st_fused_f16.p50_us;

    std::printf("\n--- 30-Layer Gated DeltaNet Benchmark (T=%u%s, FP32=90MiB / FP16=45MiB) ---\n",
                num_steps, num_steps > 1 ? " MTP Verify" : " Decode");
    std::printf("  Unfused    (4 dispatches/tok/L)   | p50: %6.3f ms | p99: %6.3f ms | %.3f ms/tok\n",
                st_unfused.p50_us / 1000.0, st_unfused.p99_us / 1000.0,
                (st_unfused.p50_us / 1000.0) / static_cast<double>(num_steps));
    std::printf("  Fused-FP32 (1 dispatch/L, 90MiB)  | p50: %6.3f ms | p99: %6.3f ms | %.3f ms/tok | %.2fx (%.1f GB/s)\n",
                st_fused.p50_us / 1000.0, st_fused.p99_us / 1000.0,
                (st_fused.p50_us / 1000.0) / static_cast<double>(num_steps), speedup, fused_eff_bw);
    std::printf("  Fused-FP16 (1 dispatch/L, 45MiB)  | p50: %6.3f ms | p99: %6.3f ms | %.3f ms/tok | %.2fx (%.1f GB/s, -50%% RAM!)\n",
                st_fused_f16.p50_us / 1000.0, st_fused_f16.p99_us / 1000.0,
                (st_fused_f16.p50_us / 1000.0) / static_cast<double>(num_steps), speedup_f16, f16_eff_bw);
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

        std::printf("=== MacFlash Gated DeltaNet Metal Kernel Benchmark (bench_deltanet) ===\n");
        std::printf("Device: %s | Config: Hk=16, Hv=48, DK=128, DV=128 (Qwen3.8-27B / Qwen4-35B-A3B)\n\n",
                    [[device name] UTF8String]);

        DeltaNetConfig cfg{};
        DeltaNetMetalRunner runner;
        if (!runner.init((__bridge void*)device, "shaders/deltanet.metal", cfg)) {
            std::fprintf(stderr, "ERROR: failed to init DeltaNetMetalRunner\n");
            return 1;
        }

        bool pass_t1 = verify_deltanet_mode(device, queue, runner, cfg, 1);
        bool pass_t4 = verify_deltanet_mode(device, queue, runner, cfg, 4);
        if (!pass_t1 || !pass_t4) {
            std::fprintf(stderr, "ERROR: Numerical verification FAILED!\n");
            return 1;
        }

        MemorySnapshot m0 = capture_memory_snapshot((__bridge void*)device);
        bench_deltanet_30layers(device, queue, runner, cfg, 1);
        bench_deltanet_30layers(device, queue, runner, cfg, 4);
        MemorySnapshot m1 = capture_memory_snapshot((__bridge void*)device);

        std::printf("\n");
        print_memory_delta("bench_deltanet", m0, m1);
        std::printf("Overall DeltaNet Verification: PASS\n");
        return 0;
    }
}
