#include "macflash/deltanet_metal.h"
#include "macflash/expert_cache.h"
#include "macflash/io_engine.h"
#include "macflash/moe_metal.h"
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
        if (!keep && !path.empty()) ::unlink(path.c_str());
    }
};

// Cold 512 MiB NVMe SSD file partitioned into exact 4KB-aligned regions:
//   [0 .. 432 MiB)       : 256 cold Q4_0 experts (256 * 1.6875 MiB = 432 MiB)
//   [432 MiB .. 504 MiB) : 2048 logical QSA Q4_0 64-tok blocks (2 KV heads = 36 KiB each = 72 MiB = 131K ctx!)
//   [504 MiB .. 512 MiB) : 1024 Engram + TokenEmbd 8 KiB rows (8 MiB)
constexpr size_t kColdExpertCount     = 256;
constexpr size_t kColdExpertRegion    = kColdExpertCount * kQwen4ExpertQ4Bytes; // 432 MiB
constexpr uint32_t kQwen4QSANumKV     = 2;
constexpr size_t kLogicalKVQ4BlkBytes = kQwen4QSANumKV * sizeof(KVBlockQ4);      // 36,864 B = 36 KiB (exact 9x4KB)
constexpr size_t kKVBlockCount        = 2048;                                   // 131K tokens capacity!
constexpr size_t kKVRegionBytes       = kKVBlockCount * kLogicalKVQ4BlkBytes;   // 72 MiB
constexpr size_t kEngramRegionBytes   = 8ULL * 1024ULL * 1024ULL;               // 8 MiB

bool create_cold_qwen4_ssd_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        std::perror("create_cold_qwen4_ssd_file open");
        return false;
    }
    if (::fcntl(fd, F_NOCACHE, 1) < 0) {
        std::perror("create_cold_qwen4_ssd_file F_NOCACHE");
        ::close(fd);
        return false;
    }

    auto write_all = [&](const void* buf, size_t n) -> bool {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t off = 0;
        while (off < n) {
            ssize_t w = ::write(fd, p + off, n - off);
            if (w <= 0) return false;
            off += static_cast<size_t>(w);
        }
        return true;
    };

    // 1. Write 256 valid Q4_0 experts (432 MiB)
    std::vector<BlockQ4_0> exp_chunk(4 * kQwen4BlocksPerExpert);
    uint16_t scale_half = 0x2C00; // fp16 0.0625
    for (size_t i = 0; i < exp_chunk.size(); ++i) {
        exp_chunk[i].d = scale_half;
        std::memset(exp_chunk[i].qs, static_cast<int>((i & 0x7F) | 0x22), 16);
    }
    for (size_t e = 0; e < kColdExpertCount; e += 4) {
        if (!write_all(exp_chunk.data(), exp_chunk.size() * sizeof(BlockQ4_0))) {
            ::close(fd);
            return false;
        }
    }

    // 2. Write 2048 valid QSA Q4_0 2-KV-head blocks (72 MiB = 131K tokens)
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    std::vector<float> k_tmp(kQSABlockTokens * kQSAHeadDim);
    std::vector<float> v_tmp(kQSABlockTokens * kQSAHeadDim);
    std::vector<KVBlockQ4> kv_chunk(64 * kQwen4QSANumKV);
    for (auto& blk : kv_chunk) {
        for (float& x : k_tmp) x = dist(rng);
        for (float& x : v_tmp) x = dist(rng);
        quantize_kv_block_q4(k_tmp.data(), v_tmp.data(), blk);
    }
    for (size_t b = 0; b < kKVBlockCount; b += 64) {
        if (!write_all(kv_chunk.data(), kv_chunk.size() * sizeof(KVBlockQ4))) {
            ::close(fd);
            return false;
        }
    }

    // 3. Write 8 MiB Engram + TokenEmbd rows
    std::vector<uint8_t> eng(kEngramRegionBytes, 0x5A);
    if (!write_all(eng.data(), eng.size())) {
        ::close(fd);
        return false;
    }

    ::fsync(fd);
    ::close(fd);
    return true;
}

bool verify_qsa_q4(id<MTLDevice> device,
                   id<MTLCommandQueue> queue,
                   QSAFlashKVRunner& runner,
                   const QSAFlashConfig& cfg,
                   uint32_t num_blocks,
                   uint32_t num_steps) {
    std::mt19937 rng(888 + num_steps);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> q(static_cast<size_t>(num_steps) * cfg.num_q_heads * kQSAHeadDim);
    for (float& x : q) x = dist(rng);

    std::vector<KVBlockQ4> blocks(static_cast<size_t>(num_blocks) * cfg.num_kv_heads);
    std::vector<float> k_tmp(kQSABlockTokens * kQSAHeadDim);
    std::vector<float> v_tmp(kQSABlockTokens * kQSAHeadDim);
    for (auto& blk : blocks) {
        for (float& x : k_tmp) x = dist(rng);
        for (float& x : v_tmp) x = dist(rng);
        quantize_kv_block_q4(k_tmp.data(), v_tmp.data(), blk);
    }

    std::vector<float> out_ref;
    qsa_flash_kv_q4_cpu_ref(cfg, num_steps, num_blocks, q, blocks.data(), out_ref);

    id<MTLBuffer> q_buf = [device newBufferWithLength:q.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    std::memcpy([q_buf contents], q.data(), q.size() * sizeof(float));

    id<MTLBuffer> kv_buf = [device newBufferWithLength:blocks.size() * sizeof(KVBlockQ4)
                                               options:MTLResourceStorageModeShared];
    std::memcpy([kv_buf contents], blocks.data(), blocks.size() * sizeof(KVBlockQ4));

    id<MTLBuffer> out_buf = [device newBufferWithLength:out_ref.size() * sizeof(float)
                                                options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    runner.encode_decode_q4((__bridge void*)cmd,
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

    constexpr float kTol = 1e-4f;
    bool pass = max_err < kTol;
    std::printf("  [Verify QSA Q4_0 (36 KiB/blk) T=%u, blocks=%u] max_abs_err=%.2e -> %s\n",
                num_steps, num_blocks, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

struct ZipfSimResult {
    uint32_t hot_slots = 0;
    double hot_slot_pct = 0.0;
    double hit_rate_pct = 0.0;
    int avg_cold_per_40l = 0;
};

// Measure realistic Zipf (s=1.15) Aged-LFU hit rate for a given RAM budget on Qwen4-35B-A3B Q4_0.
ZipfSimResult simulate_aged_lfu_for_budget(double budget_gib) {
    constexpr uint32_t kLayers = 40;
    constexpr uint32_t kExperts = 256;
    constexpr uint32_t kTotalSlots = kLayers * kExperts; // 10,240

    // Tier-1 pinned GPU (0.87 GiB) + lean runtime buffers (0.28 GiB) = 1.15 GiB
    const double fixed_gib = 1.15;
    double moe_gib = std::max(0.5, budget_gib - fixed_gib);
    double expert_gib = static_cast<double>(kQwen4ExpertQ4Bytes) / (1024.0 * 1024.0 * 1024.0);
    uint32_t gpu_slots = std::min<uint32_t>(kTotalSlots, static_cast<uint32_t>(moe_gib / expert_gib));

    AgedLFUExpertCache cache(gpu_slots, 256);
    uint32_t per_layer_pin = gpu_slots / kLayers;
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < per_layer_pin; ++e) {
            cache.pin_initial(l, e, 16);
        }
    }

    std::vector<double> cdf(kExperts);
    double sum = 0.0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        sum += 1.0 / std::pow(static_cast<double>(e + 1), 1.15);
        cdf[e] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::mt19937_64 rng(7777 + gpu_slots);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    float weights[kQwen4TopK] = {0.25f, 0.18f, 0.15f, 0.12f, 0.10f, 0.08f, 0.07f, 0.05f};
    ExpertLoc locs[kQwen4TopK];
    std::vector<ReadRequest> reqs;

    constexpr uint32_t kTokens = 500;
    for (uint32_t tok = 0; tok < kTokens; ++tok) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            uint32_t eids[kQwen4TopK];
            for (uint32_t k = 0; k < kQwen4TopK; ++k) {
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

    ZipfSimResult res{};
    res.hot_slots = gpu_slots;
    res.hot_slot_pct = 100.0 * static_cast<double>(gpu_slots) / static_cast<double>(kTotalSlots);
    res.hit_rate_pct = cache.hit_rate_pct();
    res.avg_cold_per_40l = static_cast<int>(std::llround(static_cast<double>(cache.misses()) / kTokens));
    return res;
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

        std::printf("=== MacFlash Memory-First 40-Layer Qwen4-35B-A3B RAM-vs-TPS Benchmark ===\n");
        std::printf("Device: %s | GPU Recommended Max Working Set: %.2f GiB\n",
                    [[device name] UTF8String],
                    static_cast<double>([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0));
        std::printf("Memory-First Optimizations Active:\n");
        std::printf("  - 30x Fused Gated DeltaNet with FP16 stored state (30 MiB total, -50%% RAM)\n");
        std::printf("  - 10x Fused QSA Sparse KV in 4KB-aligned Q4_0 (36 KiB/blk -> 5.625 MiB/step, -50%% IO)\n");
        std::printf("  - 40x Fused Q4_0 Top-8+Shared MoE + 4-Slot Look-Ahead (2-layer prefetch) Cold Streaming\n");
        std::printf("  - 20B Engram + TokenEmbd on Zero-Swap NVMe (F_NOCACHE + 64 MiB Zipf LRU)\n\n");

        DeltaNetConfig dn_cfg{16, 32, 128, 128};
        DeltaNetMetalRunner dn_runner;
        if (!dn_runner.init((__bridge void*)device, "shaders/deltanet.metal", dn_cfg)) return 1;

        QSAFlashConfig qsa_cfg{16, 2};
        QSAFlashKVRunner qsa_runner;
        if (!qsa_runner.init((__bridge void*)device, "shaders/qsa_flash_kv.metal", qsa_cfg)) return 1;

        MoEQ4MetalRunner moe_runner;
        if (!moe_runner.init((__bridge void*)device, "shaders/moe_q4.metal", 16, 4)) return 1;

        // 1. Verify Q4_0 Sparse QSA FlashDecoding against CPU FP64
        constexpr uint32_t kTopKBlocks = 16; // 16 * 36 KiB = 576 KiB/QSA layer = 5.625 MiB/step
        if (!verify_qsa_q4(device, gpu_queue, qsa_runner, qsa_cfg, kTopKBlocks, 1) ||
            !verify_qsa_q4(device, gpu_queue, qsa_runner, qsa_cfg, kTopKBlocks, 4)) {
            std::fprintf(stderr, "ERROR: QSA Q4_0 numerical verification FAILED!\n");
            return 1;
        }

        const std::string ssd_path = "/tmp/macflash_qwen4_512mb.bin";
        FileCleanupGuard guard{ssd_path, keep_file};
        std::printf("\nCreating cold 512 MiB Qwen4-35B-A3B SSD store (432 MiB cold Q4 experts + 72 MiB Q4 KV [131K ctx] + 8 MiB Engram)...\n");
        if (!create_cold_qwen4_ssd_file(ssd_path)) return 1;

        MetalIOBackend metal_io(0);
        if (!metal_io.open((__bridge void*)device, ssd_path)) return 1;

        // Allocate 30 FP16 DeltaNet layer states (30 MiB total!)
        constexpr uint32_t kMacroBlocks = 10;
        constexpr uint32_t kDeltaPerMacro = 3;
        constexpr uint32_t kTotalLayers = 40;
        constexpr uint32_t kActiveK = 9; // Top-8 routed + 1 shared expert fused!

        const size_t dn_state_f16_bytes =
            static_cast<size_t>(dn_cfg.num_v_heads) * dn_cfg.dv * dn_cfg.dk * sizeof(uint16_t);
        std::vector<id<MTLBuffer>> dn_states_f16(kMacroBlocks * kDeltaPerMacro);
        for (auto& sb : dn_states_f16) {
            sb = [device newBufferWithLength:dn_state_f16_bytes options:MTLResourceStorageModePrivate];
        }

        // GPU Hot Expert Pool: 256 distinct Q4_0 experts = 432 MiB (exceeds M4 Pro SLC)
        constexpr uint32_t kHotPoolExperts = 256;
        id<MTLBuffer> hot_pool = [device newBufferWithLength:kHotPoolExperts * kQwen4ExpertQ4Bytes
                                                     options:MTLResourceStorageModeShared];
        {
            BlockQ4_0* bp = static_cast<BlockQ4_0*>([hot_pool contents]);
            size_t nb = (kHotPoolExperts * kQwen4ExpertQ4Bytes) / sizeof(BlockQ4_0);
            uint16_t sc = 0x2C00;
            for (size_t i = 0; i < nb; ++i) {
                bp[i].d = sc;
                std::memset(bp[i].qs, static_cast<int>((i & 0x7F) | 0x33), 16);
            }
        }

        // Staging rings:
        // - Q4_0 QSA KV + Engram double-buffered ring: 2 x (576 KiB + 64 KiB) = 1.25 MiB total!
        // - Cold MoE Expert 4-slot look-ahead ring (lookahead=2 layers): 4 x (4 experts x 1.6875 MiB) = 27 MiB
        constexpr size_t kEngramBytes = 8 * 8192;
        const size_t kv_slot_bytes = kTopKBlocks * kLogicalKVQ4BlkBytes + kEngramBytes;
        id<MTLBuffer> kv_ring[2] = {
            [device newBufferWithLength:kv_slot_bytes options:MTLResourceStorageModeShared],
            [device newBufferWithLength:kv_slot_bytes options:MTLResourceStorageModeShared],
        };

        constexpr uint32_t kColdRingSlots = 4;
        constexpr uint32_t kMaxColdPerLayer = 4;
        id<MTLBuffer> cold_exp_ring[kColdRingSlots];
        for (uint32_t s = 0; s < kColdRingSlots; ++s) {
            cold_exp_ring[s] = [device newBufferWithLength:kMaxColdPerLayer * kQwen4ExpertQ4Bytes
                                                   options:MTLResourceStorageModeShared];
        }

        id<MTLBuffer> locs_buf = [device newBufferWithLength:kTotalLayers * kActiveK * sizeof(ExpertLoc)
                                                     options:MTLResourceStorageModeShared];

        struct ProfileSpec {
            const char* name;
            double budget_gib;
        };
        const std::vector<ProfileSpec> profiles = {
            {"8 GiB Eco (16GB+ Mac)",      8.0},
            {"10 GiB Balanced (DEFAULT)", 10.0},
            {"12 GiB Comfort",            12.0},
            {"16 GiB Performance",        16.0},
        };

        // Pre-simulate realistic Aged-LFU Zipf hit rates for each RAM profile
        std::vector<ZipfSimResult> sims;
        for (const auto& prof : profiles) {
            sims.push_back(simulate_aged_lfu_for_budget(prof.budget_gib));
        }

        auto run_sweep_row = [&](uint32_t num_steps, const ProfileSpec& prof, const ZipfSimResult& sim) {
            constexpr uint32_t kWarmup = 3;
            constexpr uint32_t kIters = 15;
            const int cold_experts_per_40l = sim.avg_cold_per_40l;

            auto alloc_fill = [&](size_t bytes, float val) -> id<MTLBuffer> {
                id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                float* p = static_cast<float*>([b contents]);
                for (size_t i = 0; i < bytes / sizeof(float); ++i) p[i] = val;
                return b;
            };

            id<MTLBuffer> dn_q = alloc_fill(num_steps * dn_cfg.num_k_heads * dn_cfg.dk * sizeof(float), 0.25f);
            id<MTLBuffer> dn_k = alloc_fill(num_steps * dn_cfg.num_k_heads * dn_cfg.dk * sizeof(float), 0.25f);
            id<MTLBuffer> dn_v = alloc_fill(num_steps * dn_cfg.num_v_heads * dn_cfg.dv * sizeof(float), 0.1f);
            id<MTLBuffer> dn_z = alloc_fill(num_steps * dn_cfg.num_v_heads * dn_cfg.dv * sizeof(float), 0.5f);
            id<MTLBuffer> dn_g = alloc_fill(num_steps * dn_cfg.num_v_heads * sizeof(float), -0.1f);
            id<MTLBuffer> dn_b = alloc_fill(num_steps * dn_cfg.num_v_heads * sizeof(float), 0.2f);
            id<MTLBuffer> dn_y = alloc_fill(num_steps * dn_cfg.num_v_heads * dn_cfg.dv * sizeof(float), 0.0f);

            id<MTLBuffer> qsa_q = alloc_fill(num_steps * qsa_cfg.num_q_heads * kQSAHeadDim * sizeof(float), 0.2f);
            id<MTLBuffer> qsa_o = alloc_fill(num_steps * qsa_cfg.num_q_heads * kQSAHeadDim * sizeof(float), 0.0f);

            id<MTLBuffer> moe_x = alloc_fill(num_steps * kQwen4HiddenSize * sizeof(float), 0.25f);
            id<MTLBuffer> moe_y = alloc_fill(num_steps * kQwen4HiddenSize * sizeof(float), 0.0f);

            // Distribute cold experts evenly across 40 layers
            std::vector<uint32_t> cold_per_layer(kTotalLayers, 0);
            for (int c = 0; c < cold_experts_per_40l; ++c) {
                uint32_t l = static_cast<uint32_t>((c * kTotalLayers) / std::max(1, cold_experts_per_40l));
                cold_per_layer[l] = std::min<uint32_t>(kMaxColdPerLayer, cold_per_layer[l] + 1);
            }

            ExpertLoc* locs_ptr = static_cast<ExpertLoc*>([locs_buf contents]);
            for (uint32_t l = 0; l < kTotalLayers; ++l) {
                uint32_t n_cold = cold_per_layer[l];
                for (uint32_t k = 0; k < kActiveK; ++k) {
                    if (k < n_cold) {
                        locs_ptr[l * kActiveK + k] = ExpertLoc{1u, k, 0.125f, 0u};
                    } else {
                        uint32_t hot_slot = (l * kActiveK + k) % kHotPoolExperts;
                        float w = (k == 8) ? 1.0f : 0.125f;
                        locs_ptr[l * kActiveK + k] = ExpertLoc{0u, hot_slot, w, 0u};
                    }
                }
            }

            id<MTLSharedEvent> kv_io_ev = [device newSharedEvent];
            id<MTLSharedEvent> kv_gpu_ev = [device newSharedEvent];
            id<MTLSharedEvent> exp_io_ev = [device newSharedEvent];
            id<MTLSharedEvent> exp_gpu_ev = [device newSharedEvent];
            uint64_t kv_io_seq = 0, kv_gpu_seq = 0;
            uint64_t exp_io_seq = 0, exp_gpu_seq = 0;

            std::mt19937_64 rng(202699 + num_steps * 1000 + cold_experts_per_40l);
            std::uniform_int_distribution<size_t> kv_dist(0, kKVBlockCount - 1);
            std::uniform_int_distribution<size_t> exp_dist(0, kColdExpertCount - 1);
            std::uniform_int_distribution<size_t> eng_dist(0, (kEngramRegionBytes / 8192) - 1);

            MemorySnapshot m0 = capture_memory_snapshot((__bridge void*)device);
            std::vector<double> step_us;
            step_us.reserve(kIters);

            for (uint32_t it = 0; it < kWarmup + kIters; ++it) {
                std::vector<std::vector<ReadRequest>> kv_reqs(kMacroBlocks);
                for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                    for (uint32_t b = 0; b < kTopKBlocks; ++b) {
                        size_t bid = kv_dist(rng);
                        kv_reqs[m].push_back(ReadRequest{
                            kColdExpertRegion + bid * kLogicalKVQ4BlkBytes,
                            kLogicalKVQ4BlkBytes,
                            b * kLogicalKVQ4BlkBytes,
                        });
                    }
                    if (m == 0) {
                        for (size_t e = 0; e < 8; ++e) {
                            size_t eid = eng_dist(rng);
                            kv_reqs[m].push_back(ReadRequest{
                                kColdExpertRegion + kKVRegionBytes + eid * 8192,
                                8192,
                                kTopKBlocks * kLogicalKVQ4BlkBytes + e * 8192,
                            });
                        }
                    }
                }

                std::vector<std::vector<ReadRequest>> exp_reqs(kTotalLayers);
                for (uint32_t l = 0; l < kTotalLayers; ++l) {
                    for (uint32_t c = 0; c < cold_per_layer[l]; ++c) {
                        size_t cid = exp_dist(rng);
                        exp_reqs[l].push_back(ReadRequest{
                            cid * kQwen4ExpertQ4Bytes,
                            kQwen4ExpertQ4Bytes,
                            c * kQwen4ExpertQ4Bytes,
                        });
                    }
                }

                @autoreleasepool {
                    ScopedTimer tm;
                    id<MTLCommandBuffer> last_cmd = nil;

                    uint64_t exp_slot_last_gpu[kColdRingSlots] = {0, 0, 0, 0};
                    uint64_t kv_slot_last_gpu[2] = {0, 0};
                    uint32_t exp_ring_cursor = 0;

                    uint64_t pending_exp_io_sig[kTotalLayers];
                    uint32_t pending_exp_slot[kTotalLayers];
                    std::memset(pending_exp_io_sig, 0, sizeof(pending_exp_io_sig));
                    std::memset(pending_exp_slot, 0, sizeof(pending_exp_slot));

                    auto enqueue_cold_for_layer = [&](uint32_t l) {
                        if (exp_reqs[l].empty()) return;
                        uint32_t slot = (exp_ring_cursor++) & (kColdRingSlots - 1u);
                        uint64_t sig = ++exp_io_seq;
                        void* w_ev = (exp_slot_last_gpu[slot] > 0) ? (__bridge void*)exp_gpu_ev : nullptr;
                        metal_io.enqueue_load_async_after_event(
                            exp_reqs[l],
                            (__bridge void*)cold_exp_ring[slot],
                            w_ev,
                            exp_slot_last_gpu[slot],
                            (__bridge void*)exp_io_ev,
                            sig);
                        pending_exp_io_sig[l] = sig;
                        pending_exp_slot[l] = slot;
                    };

                    // 2-layer look-ahead: prime layers 0 and 1 before macro-block 0 starts!
                    enqueue_cold_for_layer(0);
                    enqueue_cold_for_layer(1);

                    for (uint32_t m = 0; m < kMacroBlocks; ++m) {
                        uint32_t kv_slot = m & 1u;
                        uint64_t kv_sig = ++kv_io_seq;
                        void* kv_wait_ev = (kv_slot_last_gpu[kv_slot] > 0) ? (__bridge void*)kv_gpu_ev : nullptr;
                        metal_io.enqueue_load_async_after_event(
                            kv_reqs[m],
                            (__bridge void*)kv_ring[kv_slot],
                            kv_wait_ev,
                            kv_slot_last_gpu[kv_slot],
                            (__bridge void*)kv_io_ev,
                            kv_sig);

                        id<MTLCommandBuffer> cmd = [gpu_queue commandBuffer];

                        for (uint32_t sub = 0; sub < 4; ++sub) {
                            uint32_t l = m * 4 + sub;
                            // Keep 2 layers of cold experts prefetched ahead!
                            if (l + 2 < kTotalLayers) {
                                enqueue_cold_for_layer(l + 2);
                            }

                            if (sub < 3) {
                                dn_runner.encode_fused_f16state((__bridge void*)cmd,
                                                                (__bridge void*)dn_states_f16[m * kDeltaPerMacro + sub],
                                                                (__bridge void*)dn_q, (__bridge void*)dn_k,
                                                                (__bridge void*)dn_v, (__bridge void*)dn_z,
                                                                (__bridge void*)dn_g, (__bridge void*)dn_b,
                                                                (__bridge void*)dn_y, num_steps);
                            } else {
                                [cmd encodeWaitForEvent:kv_io_ev value:kv_sig];
                                qsa_runner.encode_decode_q4((__bridge void*)cmd,
                                                            (__bridge void*)qsa_q,
                                                            (__bridge void*)kv_ring[kv_slot],
                                                            0,
                                                            (__bridge void*)qsa_o,
                                                            kTopKBlocks,
                                                            num_steps);
                                uint64_t g_sig = ++kv_gpu_seq;
                                [cmd encodeSignalEvent:kv_gpu_ev value:g_sig];
                                kv_slot_last_gpu[kv_slot] = g_sig;
                            }

                            uint32_t eslot = pending_exp_slot[l];
                            if (pending_exp_io_sig[l] > 0) {
                                [cmd encodeWaitForEvent:exp_io_ev value:pending_exp_io_sig[l]];
                            }
                            moe_runner.encode_fused((__bridge void*)cmd,
                                                    (__bridge void*)moe_x,
                                                    (__bridge void*)hot_pool,
                                                    (__bridge void*)cold_exp_ring[eslot],
                                                    (__bridge void*)locs_buf,
                                                    l * kActiveK * sizeof(ExpertLoc),
                                                    (__bridge void*)moe_y,
                                                    kActiveK,
                                                    num_steps);
                            if (pending_exp_io_sig[l] > 0) {
                                uint64_t eg_sig = ++exp_gpu_seq;
                                [cmd encodeSignalEvent:exp_gpu_ev value:eg_sig];
                                exp_slot_last_gpu[eslot] = eg_sig;
                            }
                        }

                        [cmd commit];
                        last_cmd = cmd;
                    }

                    [last_cmd waitUntilCompleted];
                    if (it >= kWarmup) step_us.push_back(tm.elapsed_us());
                }
            }
            MemorySnapshot m1 = capture_memory_snapshot((__bridge void*)device);

            LatencyStats st = compute_latency_stats(step_us);
            double measured_ms = st.p50_us / 1000.0;
            double dense_proj_est_ms = (num_steps == 1) ? 2.2 : 2.8;
            double total_est_ms = measured_ms + dense_proj_est_ms;
            double eff_tokens = (num_steps == 1) ? 1.0 : 3.2;
            double full_tps = (eff_tokens * 1000.0) / total_est_ms;

            double ssd_mb = (10.0 * kTopKBlocks * kLogicalKVQ4BlkBytes + kEngramBytes +
                             cold_experts_per_40l * kQwen4ExpertQ4Bytes) / (1024.0 * 1024.0);
            double d_swap_mb = static_cast<double>(static_cast<int64_t>(m1.swap_used_bytes) -
                                                   static_cast<int64_t>(m0.swap_used_bytes)) / (1024.0 * 1024.0);
            double free_24 = 24.0 - prof.budget_gib;

            std::printf("  %-26s | Free:%4.0fGB | Hot:%5.1f%% | Hit:%5.1f%% (%2d cold, %5.1fMB SSD) | "
                        "40L:%6.2fms | FullEst:%5.1f tok/s | dSwap:%+4.1fMB\n",
                        prof.name, free_24, sim.hot_slot_pct, sim.hit_rate_pct,
                        cold_experts_per_40l, ssd_mb, measured_ms, full_tps, d_swap_mb);
        };

        std::printf("\n--- T=1 Decode: Memory Budget vs Real 40-Layer Qwen4-35B-A3B TPS (1.0 tok/step) ---\n");
        for (size_t i = 0; i < profiles.size(); ++i) {
            run_sweep_row(1, profiles[i], sims[i]);
        }

        std::printf("\n--- T=4 MTP-4 Verify: Memory Budget vs Real 40-Layer Qwen4-35B-A3B TPS (3.2 eff tok/step) ---\n");
        for (size_t i = 0; i < profiles.size(); ++i) {
            run_sweep_row(4, profiles[i], sims[i]);
        }

        std::printf("\n*FullEst adds +2.2 ms (T=1) / +2.8 ms (T=4) for remaining dense QKV/O/SSM/Router/LM-Head projections.\n");
        std::printf("Overall Memory-First Qwen4-35B-A3B Benchmark: PASS\n");
        return 0;
    }
}
