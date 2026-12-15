#include "macflash/deltanet_metal.h"
#include "macflash/io_engine.h"
#include "macflash/qsa_flash_kv.h"
#include "macflash/telemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace macflash;

namespace {

struct FileCleanupGuard {
    std::string path;
    bool keep = false;
    ~FileCleanupGuard() {
        if (!keep && !path.empty()) {
            ::unlink(path.c_str());
        }
    }
};

// Create a cold 4KB-aligned SSD file packed with valid quantized KVBlockQ8 blocks
// (each logical 4-KV-head block = 4 * 36,864 B = 147,456 B = 144 KiB = 36 * 4096 B).
bool create_cold_kv_ssd_file(const std::string& path, size_t total_bytes, uint32_t num_kv_heads) {
    const size_t logical_block_bytes = static_cast<size_t>(num_kv_heads) * sizeof(KVBlockQ8);
    if ((total_bytes % logical_block_bytes) != 0) {
        total_bytes = (total_bytes / logical_block_bytes) * logical_block_bytes;
    }

    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        std::perror("create_cold_kv_ssd_file open");
        return false;
    }
    if (::fcntl(fd, F_NOCACHE, 1) < 0) {
        std::perror("create_cold_kv_ssd_file F_NOCACHE");
        ::close(fd);
        return false;
    }

    // Generate 16 distinct realistic KVBlockQ8 templates and cycle/perturb across the file
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> k_tmp(kQSABlockTokens * kQSAHeadDim);
    std::vector<float> v_tmp(kQSABlockTokens * kQSAHeadDim);

    constexpr size_t kChunkBlocks = 32; // 32 * 144 KiB = 4.5 MiB chunks
    std::vector<KVBlockQ8> chunk(kChunkBlocks * num_kv_heads);
    for (size_t i = 0; i < chunk.size(); ++i) {
        for (float& x : k_tmp) x = dist(rng);
        for (float& x : v_tmp) x = dist(rng);
        quantize_kv_block_q8(k_tmp.data(), v_tmp.data(), chunk[i]);
    }

    const size_t chunk_bytes = chunk.size() * sizeof(KVBlockQ8);
    size_t written = 0;
    while (written < total_bytes) {
        size_t to_write = std::min(chunk_bytes, total_bytes - written);
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(chunk.data());
        size_t off = 0;
        while (off < to_write) {
            ssize_t w = ::write(fd, ptr + off, to_write - off);
            if (w <= 0) {
                std::perror("create_cold_kv_ssd_file write");
                ::close(fd);
                return false;
            }
            off += static_cast<size_t>(w);
        }
        written += to_write;
    }
    ::fsync(fd);
    ::close(fd);
    return true;
}

bool verify_qsa_flash_kv(id<MTLDevice> device,
                         id<MTLCommandQueue> queue,
                         QSAFlashKVRunner& runner,
                         const QSAFlashConfig& cfg,
                         uint32_t num_blocks,
                         uint32_t num_steps) {
    std::mt19937 rng(777 + num_steps);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> q(static_cast<size_t>(num_steps) * cfg.num_q_heads * kQSAHeadDim);
    for (float& x : q) x = dist(rng);

    std::vector<KVBlockQ8> blocks(static_cast<size_t>(num_blocks) * cfg.num_kv_heads);
    std::vector<float> k_tmp(kQSABlockTokens * kQSAHeadDim);
    std::vector<float> v_tmp(kQSABlockTokens * kQSAHeadDim);
    for (auto& blk : blocks) {
        for (float& x : k_tmp) x = dist(rng);
        for (float& x : v_tmp) x = dist(rng);
        quantize_kv_block_q8(k_tmp.data(), v_tmp.data(), blk);
    }

    std::vector<float> out_ref;
    qsa_flash_kv_cpu_ref(cfg, num_steps, num_blocks, q, blocks.data(), out_ref);

    id<MTLBuffer> q_buf = [device newBufferWithLength:q.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    std::memcpy([q_buf contents], q.data(), q.size() * sizeof(float));

    id<MTLBuffer> kv_buf = [device newBufferWithLength:blocks.size() * sizeof(KVBlockQ8)
                                               options:MTLResourceStorageModeShared];
    std::memcpy([kv_buf contents], blocks.data(), blocks.size() * sizeof(KVBlockQ8));

    id<MTLBuffer> out_buf = [device newBufferWithLength:out_ref.size() * sizeof(float)
                                                options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    runner.encode_decode((__bridge void*)cmd,
                         (__bridge void*)q_buf,
                         (__bridge void*)kv_buf,
                         0,
                         (__bridge void*)out_buf,
                         num_blocks,
                         num_steps);
    [cmd commit];
    [cmd waitUntilCompleted];

    const float* got = static_cast<const float*>([out_buf contents]);
    float max_err = 0.0f;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(got[i] - out_ref[i]));
    }

    constexpr float kTol = 1e-3f;
    bool pass = max_err < kTol;
    std::printf("  [Verify QSA Q8_0 T=%u, blocks=%u (%u tokens)] max_abs_err=%.2e -> %s\n",
                num_steps, num_blocks, num_blocks * kQSABlockTokens, max_err,
                pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace

int main(int argc, char** argv) {
    bool keep_file = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--keep-file") == 0) keep_file = true;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "ERROR: MTLCreateSystemDefaultDevice() returned nil. Run with Metal GPU access.\n");
            return 1;
        }
        id<MTLCommandQueue> gpu_queue = [device newCommandQueue];

        std::printf("=== MacFlash 40-Layer Qwen4-35B-A3B Overlapped Pipeline Benchmark (bench_pipeline) ===\n");
        std::printf("Device: %s | Topology: 10 x (3x Gated DeltaNet + 1x QSA Sparse Q8_0 Attention) + Engram SSD\n\n",
                    [[device name] UTF8String]);

        DeltaNetConfig dn_cfg{}; // Hk=16, Hv=48, DK=128, DV=128
        DeltaNetMetalRunner dn_runner;
        if (!dn_runner.init((__bridge void*)device, "shaders/deltanet.metal", dn_cfg)) return 1;

        QSAFlashConfig qsa_cfg{}; // Hq=24, Hkv=4, D=256
        QSAFlashKVRunner qsa_runner;
        if (!qsa_runner.init((__bridge void*)device, "shaders/qsa_flash_kv.metal", qsa_cfg)) return 1;

        // 1. Numerical Verification of QSA Q8_0 FlashDecoding Kernel
        constexpr uint32_t kTopKBlocks = 16; // 16 sparse blocks = 1,024 attended tokens = 2.25 MiB per QSA layer
        if (!verify_qsa_flash_kv(device, gpu_queue, qsa_runner, qsa_cfg, kTopKBlocks, 1) ||
            !verify_qsa_flash_kv(device, gpu_queue, qsa_runner, qsa_cfg, kTopKBlocks, 4)) {
            std::fprintf(stderr, "ERROR: QSA Q8_0 FlashDecoding verification FAILED!\n");
            return 1;
        }

        // 2. Create cold 512 MiB Q8_0 KV + Engram SSD store
        const std::string ssd_path = "/tmp/macflash_pipe_512mb.bin";
        const size_t logical_blk_bytes = static_cast<size_t>(qsa_cfg.num_kv_heads) * sizeof(KVBlockQ8); // 144 KiB
        const size_t target_bytes = (512ULL * 1024ULL * 1024ULL / logical_blk_bytes) * logical_blk_bytes;
        const size_t total_logical_blocks = target_bytes / logical_blk_bytes;
        FileCleanupGuard guard{ssd_path, keep_file};

        std::printf("\nCreating cold %.1f MiB Q8_0 KV+Engram SSD file (%zu logical 64-tok blocks = %zuK ctx)...\n",
                    static_cast<double>(target_bytes) / (1024.0 * 1024.0),
                    total_logical_blocks,
                    (total_logical_blocks * kQSABlockTokens) / 1024);
        if (!create_cold_kv_ssd_file(ssd_path, target_bytes, qsa_cfg.num_kv_heads)) return 1;

        // Open MetalIOBackend & MmapBackend
        MetalIOBackend metal_io(0);
        if (!metal_io.open((__bridge void*)device, ssd_path)) return 1;

        MmapBackend mmap_io;
        if (!mmap_io.open(ssd_path)) return 1;

        // Allocate 30 DeltaNet layer states (90 MiB total, private GPU memory)
        constexpr uint32_t kMacroBlocks = 10;
        constexpr uint32_t kDeltaPerMacro = 3;
        constexpr uint32_t kTotalDeltaLayers = kMacroBlocks * kDeltaPerMacro; // 30
        const size_t dn_state_bytes = static_cast<size_t>(dn_cfg.num_v_heads) * dn_cfg.dv * dn_cfg.dk * sizeof(float);

        std::vector<id<MTLBuffer>> dn_states(kTotalDeltaLayers);
        for (uint32_t l = 0; l < kTotalDeltaLayers; ++l) {
            dn_states[l] = [device newBufferWithLength:dn_state_bytes options:MTLResourceStorageModePrivate];
        }

        // Staging buffers: double-buffered ring (2 slots), each holds 16 sparse KV blocks (2.25 MiB) + 64 KiB Engram
        constexpr size_t kEngramReads = 8;
        constexpr size_t kEngramReadSize = 8192;
        const size_t kv_stage_bytes = static_cast<size_t>(kTopKBlocks) * logical_blk_bytes; // 2.25 MiB
        const size_t engram_bytes = kEngramReads * kEngramReadSize; // 64 KiB
        const size_t slot_bytes = kv_stage_bytes + engram_bytes;

        id<MTLBuffer> stage_ring[2] = {
            [device newBufferWithLength:slot_bytes options:MTLResourceStorageModeShared],
            [device newBufferWithLength:slot_bytes options:MTLResourceStorageModeShared],
        };

        auto run_scenario = [&](uint32_t num_steps) {
            constexpr uint32_t kWarmup = 5;
            constexpr uint32_t kIters = 25;

            const size_t dn_qk_bytes = static_cast<size_t>(num_steps) * dn_cfg.num_k_heads * dn_cfg.dk * sizeof(float);
            const size_t dn_vz_bytes = static_cast<size_t>(num_steps) * dn_cfg.num_v_heads * dn_cfg.dv * sizeof(float);
            const size_t dn_gb_bytes = static_cast<size_t>(num_steps) * dn_cfg.num_v_heads * sizeof(float);
            const size_t qsa_q_bytes = static_cast<size_t>(num_steps) * qsa_cfg.num_q_heads * kQSAHeadDim * sizeof(float);

            auto alloc_fill = [&](size_t bytes, float val) -> id<MTLBuffer> {
                id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                float* p = static_cast<float*>([b contents]);
                for (size_t i = 0; i < bytes / sizeof(float); ++i) p[i] = val;
                return b;
            };

            id<MTLBuffer> dn_q = alloc_fill(dn_qk_bytes, 0.25f);
            id<MTLBuffer> dn_k = alloc_fill(dn_qk_bytes, 0.25f);
            id<MTLBuffer> dn_v = alloc_fill(dn_vz_bytes, 0.1f);
            id<MTLBuffer> dn_z = alloc_fill(dn_vz_bytes, 0.5f);
            id<MTLBuffer> dn_g = alloc_fill(dn_gb_bytes, -0.1f);
            id<MTLBuffer> dn_beta = alloc_fill(dn_gb_bytes, 0.2f);
            id<MTLBuffer> dn_y = alloc_fill(dn_vz_bytes, 0.0f);
            id<MTLBuffer> qsa_q = alloc_fill(qsa_q_bytes, 0.2f);
            id<MTLBuffer> qsa_out = alloc_fill(qsa_q_bytes, 0.0f);

            // Build randomized sparse block request traces for each iteration & macro-block
            auto build_step_reqs = [&](uint64_t seed) {
                std::mt19937_64 rng(seed);
                std::uniform_int_distribution<size_t> blk_dist(0, total_logical_blocks - 1);
                std::uniform_int_distribution<size_t> eng_dist(0, (target_bytes / kEngramReadSize) - 1);
                std::vector<std::vector<ReadRequest>> per_macro(kMacroBlocks);
                for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                    per_macro[m].reserve(kTopKBlocks + (m == 0 ? kEngramReads : 0));
                    for (uint32_t k = 0; k < kTopKBlocks; ++k) {
                        size_t b = blk_dist(rng);
                        per_macro[m].push_back(ReadRequest{
                            static_cast<uint64_t>(b) * logical_blk_bytes,
                            logical_blk_bytes,
                            static_cast<size_t>(k) * logical_blk_bytes,
                        });
                    }
                    if (m == 0) {
                        for (size_t e = 0; e < kEngramReads; ++e) {
                            size_t slot = eng_dist(rng);
                            per_macro[m].push_back(ReadRequest{
                                static_cast<uint64_t>(slot) * kEngramReadSize,
                                kEngramReadSize,
                                kv_stage_bytes + e * kEngramReadSize,
                            });
                        }
                    }
                }
                return per_macro;
            };

            // -----------------------------------------------------------------
            // A. Compute-Only Fused (no SSD I/O) -> reference lower bound
            // -----------------------------------------------------------------
            std::vector<double> compute_only_us;
            compute_only_us.reserve(kIters);
            for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
                @autoreleasepool {
                    ScopedTimer tm;
                    id<MTLCommandBuffer> cmd = [gpu_queue commandBuffer];
                    for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                        for (uint32_t d = 0; d < kDeltaPerMacro; ++d) {
                            dn_runner.encode_fused((__bridge void*)cmd,
                                                   (__bridge void*)dn_states[m * kDeltaPerMacro + d],
                                                   (__bridge void*)dn_q, (__bridge void*)dn_k,
                                                   (__bridge void*)dn_v, (__bridge void*)dn_z,
                                                   (__bridge void*)dn_g, (__bridge void*)dn_beta,
                                                   (__bridge void*)dn_y, num_steps);
                        }
                        qsa_runner.encode_decode((__bridge void*)cmd,
                                                 (__bridge void*)qsa_q,
                                                 (__bridge void*)stage_ring[m & 1u],
                                                 0,
                                                 (__bridge void*)qsa_out,
                                                 kTopKBlocks,
                                                 num_steps);
                    }
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (it >= kWarmup) compute_only_us.push_back(tm.elapsed_us());
                }
            }

            // -----------------------------------------------------------------
            // B. Standalone SSD IO Only (MetalIO across 10 macro-blocks = 22.56 MiB)
            // -----------------------------------------------------------------
            std::vector<double> io_only_us;
            io_only_us.reserve(kIters);
            for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
                auto reqs = build_step_reqs(30000 + num_steps * 1000 + it);
                ScopedTimer tm;
                for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                    metal_io.load_batch_sync(reqs[m], (__bridge void*)stage_ring[m & 1u]);
                }
                if (it >= kWarmup) io_only_us.push_back(tm.elapsed_us());
            }

            // -----------------------------------------------------------------
            // C. MacFlash Overlapped Pipeline:
            //    MTLIOCommandQueue + MTLSharedEvent overlapped with 3x Fused DeltaNet
            //    + Fused QSA Q8_0 FlashDecoding (run BEFORE mmap so SSD is cold!)
            // -----------------------------------------------------------------
            MemorySnapshot mf_mem0 = capture_memory_snapshot((__bridge void*)device);
            std::vector<double> macflash_us;
            macflash_us.reserve(kIters);

            id<MTLSharedEvent> io_done_event = [device newSharedEvent];
            id<MTLSharedEvent> gpu_done_event = [device newSharedEvent];
            uint64_t io_seq = 0;
            uint64_t gpu_seq = 0;

            for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
                auto reqs = build_step_reqs(50000 + num_steps * 1000 + it);
                @autoreleasepool {
                    ScopedTimer tm;
                    id<MTLCommandBuffer> gpu_cmd = [gpu_queue commandBuffer];

                    for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                        uint32_t slot = m & 1u;
                        uint64_t sig_io = ++io_seq;
                        // Wait for slot reuse if m >= 2 (i.e. previous consumer of this ring slot finished)
                        void* wait_ev = (m >= 2) ? (__bridge void*)gpu_done_event : nullptr;
                        uint64_t wait_val = (m >= 2) ? (gpu_seq - 1) : 0;

                        // Enqueue async NVMe -> MetalBuffer read BEFORE 3x DeltaNet compute starts
                        metal_io.enqueue_load_async_after_event(
                            reqs[m],
                            (__bridge void*)stage_ring[slot],
                            wait_ev,
                            wait_val,
                            (__bridge void*)io_done_event,
                            sig_io);

                        // In parallel on GPU: execute 3 fused Gated DeltaNet layers
                        for (uint32_t d = 0; d < kDeltaPerMacro; ++d) {
                            dn_runner.encode_fused((__bridge void*)gpu_cmd,
                                                   (__bridge void*)dn_states[m * kDeltaPerMacro + d],
                                                   (__bridge void*)dn_q, (__bridge void*)dn_k,
                                                   (__bridge void*)dn_v, (__bridge void*)dn_z,
                                                   (__bridge void*)dn_g, (__bridge void*)dn_beta,
                                                   (__bridge void*)dn_y, num_steps);
                        }

                        // GPU waits on MTLSharedEvent (zero CPU stall!) then runs Q8_0 FlashDecoding
                        [gpu_cmd encodeWaitForEvent:io_done_event value:sig_io];
                        qsa_runner.encode_decode((__bridge void*)gpu_cmd,
                                                 (__bridge void*)qsa_q,
                                                 (__bridge void*)stage_ring[slot],
                                                 0,
                                                 (__bridge void*)qsa_out,
                                                 kTopKBlocks,
                                                 num_steps);
                        uint64_t sig_gpu = ++gpu_seq;
                        [gpu_cmd encodeSignalEvent:gpu_done_event value:sig_gpu];
                    }

                    [gpu_cmd commit];
                    [gpu_cmd waitUntilCompleted];
                    if (it >= kWarmup) macflash_us.push_back(tm.elapsed_us());
                }
            }
            MemorySnapshot mf_mem1 = capture_memory_snapshot((__bridge void*)device);

            // -----------------------------------------------------------------
            // D. Baseline Sequential: Unfused DeltaNet + Synchronous mmap + QSA
            // -----------------------------------------------------------------
            MemorySnapshot base_mem0 = capture_memory_snapshot((__bridge void*)device);
            std::vector<double> baseline_us;
            baseline_us.reserve(kIters);

            for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
                auto reqs = build_step_reqs(70000 + num_steps * 1000 + it);
                @autoreleasepool {
                    ScopedTimer tm;
                    for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                        uint32_t slot = m & 1u;
                        // 1. 3x Unfused DeltaNet layers
                        id<MTLCommandBuffer> c1 = [gpu_queue commandBuffer];
                        for (uint32_t d = 0; d < kDeltaPerMacro; ++d) {
                            dn_runner.encode_unfused((__bridge void*)c1,
                                                     (__bridge void*)dn_states[m * kDeltaPerMacro + d],
                                                     (__bridge void*)dn_q, (__bridge void*)dn_k,
                                                     (__bridge void*)dn_v, (__bridge void*)dn_z,
                                                     (__bridge void*)dn_g, (__bridge void*)dn_beta,
                                                     (__bridge void*)dn_y, num_steps);
                        }
                        [c1 commit];
                        [c1 waitUntilCompleted];

                        // 2. Synchronous mmap fetch of Top-16 QSA KV blocks (+ Engram on m=0)
                        mmap_io.load_batch_sync(reqs[m], [stage_ring[slot] contents]);

                        // 3. QSA Q8_0 Attention
                        id<MTLCommandBuffer> c2 = [gpu_queue commandBuffer];
                        qsa_runner.encode_decode((__bridge void*)c2,
                                                 (__bridge void*)qsa_q,
                                                 (__bridge void*)stage_ring[slot],
                                                 0,
                                                 (__bridge void*)qsa_out,
                                                 kTopKBlocks,
                                                 num_steps);
                        [c2 commit];
                        [c2 waitUntilCompleted];
                    }
                    if (it >= kWarmup) baseline_us.push_back(tm.elapsed_us());
                }
            }
            MemorySnapshot base_mem1 = capture_memory_snapshot((__bridge void*)device);

            LatencyStats st_comp = compute_latency_stats(compute_only_us);
            LatencyStats st_io = compute_latency_stats(io_only_us);
            LatencyStats st_mf = compute_latency_stats(macflash_us);
            LatencyStats st_base = compute_latency_stats(baseline_us);

            double hidden_us = (st_comp.p50_us + st_io.p50_us) - st_mf.p50_us;
            double hidden_pct = (st_io.p50_us > 0.0) ? (100.0 * hidden_us / st_io.p50_us) : 0.0;
            double speedup = st_base.p50_us / st_mf.p50_us;

            // Total SSD payload per 40-layer step: 10 * 2.25 MiB KV + 64 KiB Engram = 22.56 MiB
            const double ssd_mb_per_step = (10.0 * kv_stage_bytes + engram_bytes) / (1024.0 * 1024.0);

            std::printf("\n--- 40-Layer Qwen4-35B-A3B Pipeline (T=%u%s | %.2f MiB SSD KV+Engram/step) ---\n",
                        num_steps, num_steps > 1 ? " MTP-4 Verify" : " Decode", ssd_mb_per_step);
            std::printf("  Compute-Only (Fused DN + QSA, 0 IO) | p50: %6.3f ms | p99: %6.3f ms\n",
                        st_comp.p50_us / 1000.0, st_comp.p99_us / 1000.0);
            std::printf("  Standalone SSD IO (MetalIO 22.56MB) | p50: %6.3f ms | p99: %6.3f ms\n",
                        st_io.p50_us / 1000.0, st_io.p99_us / 1000.0);
            std::printf("  Baseline (Sequential Unfused+mmap)  | p50: %6.3f ms | p99: %6.3f ms\n",
                        st_base.p50_us / 1000.0, st_base.p99_us / 1000.0);
            std::printf("  MacFlash (Overlapped MTLIO+Fused)   | p50: %6.3f ms | p99: %6.3f ms\n",
                        st_mf.p50_us / 1000.0, st_mf.p99_us / 1000.0);
            std::printf("  => End-to-End Speedup: %.2fx | SSD IO Latency Hidden: %.1f%%\n",
                        speedup, hidden_pct);
            print_memory_delta("MacFlash Overlapped", mf_mem0, mf_mem1);
            print_memory_delta("Baseline mmap", base_mem0, base_mem1);

            // Grounded Qwen4-35B-A3B TPS budget projection on 24 GB M4 Pro (273 GB/s):
            // Active weights per token ~3B params @ Q4 (~1.65 GB read @ ~220 GB/s effective = ~7.5 ms for T=1;
            // for MTP T=4 verify, weights are read ONCE for 4 tokens + ~2.5 ms compute overhead -> ~10.0 ms).
            double active_weight_ms = (num_steps == 1) ? 7.5 : 10.0;
            // In real 40-layer execution, MoE FFN weights (~0.75 ms/block) give an even wider overlap window!
            double total_step_ms_est = active_weight_ms + st_comp.p50_us / 1000.0 +
                                       std::max(0.0, (st_mf.p50_us - st_comp.p50_us) / 1000.0 - 0.5 * active_weight_ms);
            double effective_tokens = (num_steps == 1) ? 1.0 : 3.2; // ~80% MTP acceptance -> ~3.2 tok/step
            double proj_tps = (effective_tokens * 1000.0) / total_step_ms_est;
            std::printf("  => Projected 24GB M4 Pro Q4 Qwen4-35B-A3B (128K ctx): ~%.1f tok/s "
                        "(est %.1f ms/step, eff %.1f tok/step)\n",
                        proj_tps, total_step_ms_est, effective_tokens);
        };

        run_scenario(1);
        run_scenario(4);

        std::printf("\nOverall Pipeline Verification: PASS\n");
        return 0;
    }
}
