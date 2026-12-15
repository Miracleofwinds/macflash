#include "macflash/io_engine.h"
#include "macflash/telemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Precompute discrete Zipf CDF over N slots with exponent s (e.g. s = 1.05).
std::vector<double> build_zipf_cdf(size_t n_slots, double s) {
    std::vector<double> cdf(n_slots);
    double sum = 0.0;
    for (size_t i = 0; i < n_slots; ++i) {
        sum += 1.0 / std::pow(static_cast<double>(i + 1), s);
        cdf[i] = sum;
    }
    for (size_t i = 0; i < n_slots; ++i) {
        cdf[i] /= sum;
    }
    return cdf;
}

size_t sample_zipf(const std::vector<double>& cdf, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng);
    auto it = std::lower_bound(cdf.begin(), cdf.end(), r);
    size_t idx = static_cast<size_t>(std::distance(cdf.begin(), it));
    return std::min(idx, cdf.size() - 1);
}

struct WorkloadSpec {
    std::string name;
    size_t reads_per_step;
    size_t read_size_bytes;
    size_t num_steps;
    bool zipf;
};

std::vector<std::vector<ReadRequest>> generate_trace(const WorkloadSpec& w,
                                                     size_t file_size,
                                                     uint64_t seed) {
    size_t num_slots = file_size / w.read_size_bytes;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> uni(0, num_slots - 1);

    // Shuffle slot mapping for Zipf so hot entries are spread randomly across the 1 GiB file
    std::vector<size_t> zipf_slots;
    std::vector<double> zipf_cdf;
    if (w.zipf) {
        size_t active_vocab = std::min<size_t>(num_slots, 32768);
        zipf_slots.resize(active_vocab);
        for (size_t i = 0; i < active_vocab; ++i) {
            zipf_slots[i] = (i * 1315423911ULL) % num_slots;
        }
        zipf_cdf = build_zipf_cdf(active_vocab, 1.05);
    }

    std::vector<std::vector<ReadRequest>> trace(w.num_steps);
    for (size_t s = 0; s < w.num_steps; ++s) {
        trace[s].resize(w.reads_per_step);
        for (size_t r = 0; r < w.reads_per_step; ++r) {
            size_t slot = w.zipf ? zipf_slots[sample_zipf(zipf_cdf, rng)] : uni(rng);
            trace[s][r] = ReadRequest{
                static_cast<uint64_t>(slot) * w.read_size_bytes,
                w.read_size_bytes,
                r * w.read_size_bytes,
            };
        }
    }
    return trace;
}

void print_result_row(const char* backend_name,
                      const LatencyStats& st,
                      size_t bytes_per_step,
                      double hit_rate_pct,
                      bool verified,
                      const MemorySnapshot& before,
                      const MemorySnapshot& after) {
    double bw_gbs = (static_cast<double>(bytes_per_step) / (st.mean_us * 1e-6)) / 1e9;
    double d_phys_mb = static_cast<double>(static_cast<int64_t>(after.phys_footprint_bytes) -
                                           static_cast<int64_t>(before.phys_footprint_bytes)) /
                       (1024.0 * 1024.0);
    double d_swap_mb = static_cast<double>(static_cast<int64_t>(after.swap_used_bytes) -
                                           static_cast<int64_t>(before.swap_used_bytes)) /
                       (1024.0 * 1024.0);

    std::printf(
        "  %-28s | p50: %6.3f ms | p95: %6.3f ms | p99: %6.3f ms | %5.2f GB/s | "
        "hit: %5.1f%% | dPhys: %+6.1f MiB | dSwap: %+5.1f MiB | %s\n",
        backend_name,
        st.p50_us / 1000.0,
        st.p95_us / 1000.0,
        st.p99_us / 1000.0,
        bw_gbs,
        hit_rate_pct,
        d_phys_mb,
        d_swap_mb,
        verified ? "PASS" : "FAIL");
}

} // namespace

int main(int argc, char** argv) {
    bool keep_file = false;
    size_t file_mb = 1024; // 1 GiB default
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--keep-file") == 0) {
            keep_file = true;
        } else if (std::strcmp(argv[i], "--size-mb") == 0 && i + 1 < argc) {
            file_mb = static_cast<size_t>(std::atoi(argv[++i]));
        }
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "ERROR: MTLCreateSystemDefaultDevice() returned nil. Run with Metal GPU access.\n");
            return 1;
        }

        std::printf("=== MacFlash Storage Layer Benchmark (bench_io) ===\n");
        std::printf("Device: %s | Unified Memory: %s | Recommended Max Working Set: %.2f GiB\n",
                    [[device name] UTF8String],
                    [device hasUnifiedMemory] ? "YES" : "NO",
                    static_cast<double>([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0));

        const std::string path = "/tmp/macflash_bench_1gb.bin";
        const size_t file_size = file_mb * 1024ULL * 1024ULL;
        FileCleanupGuard guard{path, keep_file};

        std::printf("Creating cold %zu MiB 4KB-aligned SSD test file at %s (F_NOCACHE write)...\n",
                    file_mb, path.c_str());
        ScopedTimer t_create;
        if (!create_cold_test_file(path, file_size)) {
            std::fprintf(stderr, "ERROR: failed to create test file\n");
            return 1;
        }
        std::printf("Created cold file in %.2f s (%.2f GB/s write)\n\n",
                    t_create.elapsed_ms() / 1000.0,
                    (static_cast<double>(file_size) / (t_create.elapsed_ms() * 1e-3)) / 1e9);

        const std::vector<WorkloadSpec> workloads = {
            {"Engram 20B-style (Zipf, 8x8 KiB)", 8, 8 * 1024, 500, true},
            {"Engram 20B-style (Uniform worst-case, 8x8 KiB)", 8, 8 * 1024, 500, false},
            {"Cold MoE Experts (Uniform, 2x512 KiB)", 2, 512 * 1024, 200, false},
            {"QSA Sparse KV Top-16 (Uniform, 16x144 KiB = 2.25 MiB)", 16, 144 * 1024, 100, false},
        };

        bool all_passed = true;

        // Allocate reusable aligned staging buffers (max batch = 16 * 144 KiB = 2.25 MiB)
        constexpr size_t kMaxBatchBytes = 4 * 1024 * 1024;
        void* cpu_buf = nullptr;
        if (::posix_memalign(&cpu_buf, kPageSize, kMaxBatchBytes) != 0) {
            std::fprintf(stderr, "ERROR: posix_memalign failed\n");
            return 1;
        }
        id<MTLBuffer> mtl_buf = [device newBufferWithLength:kMaxBatchBytes
                                                    options:MTLResourceStorageModeShared];

        for (size_t wi = 0; wi < workloads.size(); ++wi) {
            const auto& w = workloads[wi];
            size_t batch_bytes = w.reads_per_step * w.read_size_bytes;
            std::printf("--- Workload %zu: %s (%zu steps, %.2f KiB/step) ---\n",
                        wi + 1, w.name.c_str(), w.num_steps,
                        static_cast<double>(batch_bytes) / 1024.0);

            // Generate separate seeds per backend so cold SSD reads aren't accidentally cached by a prior backend
            auto trace_metal = generate_trace(w, file_size, 1000 + wi * 10 + 1);
            auto trace_metal_lru = generate_trace(w, file_size, 1000 + wi * 10 + 2);
            auto trace_direct = generate_trace(w, file_size, 1000 + wi * 10 + 3);
            auto trace_direct_lru = generate_trace(w, file_size, 1000 + wi * 10 + 4);
            auto trace_mmap = generate_trace(w, file_size, 1000 + wi * 10 + 5);

            // 1. MetalIOBackend (no cache, pure NVMe -> MTLBuffer)
            {
                MetalIOBackend backend(0);
                if (!backend.open((__bridge void*)device, path)) return 1;
                MemorySnapshot b0 = capture_memory_snapshot((__bridge void*)device);
                std::vector<double> lat_us;
                lat_us.reserve(w.num_steps);
                bool ok = true;
                for (size_t s = 0; s < w.num_steps; ++s) {
                    ScopedTimer tm;
                    if (!backend.load_batch_sync(trace_metal[s], (__bridge void*)mtl_buf)) {
                        ok = false;
                        break;
                    }
                    lat_us.push_back(tm.elapsed_us());
                    const uint8_t* ptr = static_cast<const uint8_t*>([mtl_buf contents]);
                    for (const auto& req : trace_metal[s]) {
                        if (!verify_page_buffer(ptr + req.dst_offset, req.file_offset, req.size_bytes)) {
                            ok = false;
                        }
                    }
                }
                MemorySnapshot b1 = capture_memory_snapshot((__bridge void*)device);
                all_passed = all_passed && ok;
                print_result_row("MetalIO (MTLIOCommandQueue)",
                                 compute_latency_stats(lat_us), batch_bytes, 0.0, ok, b0, b1);
            }

            // 2. MetalIOBackend + 64 MiB Zipf LRU (for Zipf Engram workload)
            if (w.zipf) {
                MetalIOBackend backend(64ULL * 1024ULL * 1024ULL);
                if (!backend.open((__bridge void*)device, path)) return 1;
                MemorySnapshot b0 = capture_memory_snapshot((__bridge void*)device);
                std::vector<double> lat_us;
                lat_us.reserve(w.num_steps);
                bool ok = true;
                for (size_t s = 0; s < w.num_steps; ++s) {
                    ScopedTimer tm;
                    if (!backend.load_batch_sync(trace_metal_lru[s], (__bridge void*)mtl_buf)) {
                        ok = false;
                        break;
                    }
                    lat_us.push_back(tm.elapsed_us());
                    const uint8_t* ptr = static_cast<const uint8_t*>([mtl_buf contents]);
                    for (const auto& req : trace_metal_lru[s]) {
                        if (!verify_page_buffer(ptr + req.dst_offset, req.file_offset, req.size_bytes)) {
                            ok = false;
                        }
                    }
                }
                MemorySnapshot b1 = capture_memory_snapshot((__bridge void*)device);
                double total = static_cast<double>(backend.cache_hits() + backend.cache_misses());
                double hit_pct = total > 0 ? (100.0 * static_cast<double>(backend.cache_hits()) / total) : 0.0;
                all_passed = all_passed && ok;
                print_result_row("MetalIO + 64MiB Zipf LRU",
                                 compute_latency_stats(lat_us), batch_bytes, hit_pct, ok, b0, b1);
            }

            // 3. DirectPreadBackend (F_NOCACHE, 8 threads, no cache)
            {
                DirectPreadBackend backend(8, 0);
                if (!backend.open(path)) return 1;
                MemorySnapshot b0 = capture_memory_snapshot((__bridge void*)device);
                std::vector<double> lat_us;
                lat_us.reserve(w.num_steps);
                bool ok = true;
                for (size_t s = 0; s < w.num_steps; ++s) {
                    ScopedTimer tm;
                    if (!backend.load_batch_sync(trace_direct[s], cpu_buf)) {
                        ok = false;
                        break;
                    }
                    lat_us.push_back(tm.elapsed_us());
                    const uint8_t* ptr = static_cast<const uint8_t*>(cpu_buf);
                    for (const auto& req : trace_direct[s]) {
                        if (!verify_page_buffer(ptr + req.dst_offset, req.file_offset, req.size_bytes)) {
                            ok = false;
                        }
                    }
                }
                MemorySnapshot b1 = capture_memory_snapshot((__bridge void*)device);
                all_passed = all_passed && ok;
                print_result_row("DirectPread (F_NOCACHE 8T)",
                                 compute_latency_stats(lat_us), batch_bytes, 0.0, ok, b0, b1);
            }

            // 4. DirectPreadBackend + 64 MiB Zipf LRU (for Zipf workload)
            if (w.zipf) {
                DirectPreadBackend backend(8, 64ULL * 1024ULL * 1024ULL);
                if (!backend.open(path)) return 1;
                MemorySnapshot b0 = capture_memory_snapshot((__bridge void*)device);
                std::vector<double> lat_us;
                lat_us.reserve(w.num_steps);
                bool ok = true;
                for (size_t s = 0; s < w.num_steps; ++s) {
                    ScopedTimer tm;
                    if (!backend.load_batch_sync(trace_direct_lru[s], cpu_buf)) {
                        ok = false;
                        break;
                    }
                    lat_us.push_back(tm.elapsed_us());
                    const uint8_t* ptr = static_cast<const uint8_t*>(cpu_buf);
                    for (const auto& req : trace_direct_lru[s]) {
                        if (!verify_page_buffer(ptr + req.dst_offset, req.file_offset, req.size_bytes)) {
                            ok = false;
                        }
                    }
                }
                MemorySnapshot b1 = capture_memory_snapshot((__bridge void*)device);
                double total = static_cast<double>(backend.cache_hits() + backend.cache_misses());
                double hit_pct = total > 0 ? (100.0 * static_cast<double>(backend.cache_hits()) / total) : 0.0;
                all_passed = all_passed && ok;
                print_result_row("DirectPread + 64MiB LRU",
                                 compute_latency_stats(lat_us), batch_bytes, hit_pct, ok, b0, b1);
            }

            // 5. MmapBackend (POSIX mmap + MADV_RANDOM) -- run last so UBC warming does not skew cold tests
            {
                MmapBackend backend;
                if (!backend.open(path)) return 1;
                MemorySnapshot b0 = capture_memory_snapshot((__bridge void*)device);
                std::vector<double> lat_us;
                lat_us.reserve(w.num_steps);
                bool ok = true;
                for (size_t s = 0; s < w.num_steps; ++s) {
                    ScopedTimer tm;
                    if (!backend.load_batch_sync(trace_mmap[s], cpu_buf)) {
                        ok = false;
                        break;
                    }
                    lat_us.push_back(tm.elapsed_us());
                    const uint8_t* ptr = static_cast<const uint8_t*>(cpu_buf);
                    for (const auto& req : trace_mmap[s]) {
                        if (!verify_page_buffer(ptr + req.dst_offset, req.file_offset, req.size_bytes)) {
                            ok = false;
                        }
                    }
                }
                MemorySnapshot b1 = capture_memory_snapshot((__bridge void*)device);
                all_passed = all_passed && ok;
                print_result_row("Mmap (MADV_RANDOM baseline)",
                                 compute_latency_stats(lat_us), batch_bytes, 0.0, ok, b0, b1);
            }
            std::printf("\n");
        }

        std::free(cpu_buf);
        std::printf("Overall IO Verification: %s\n", all_passed ? "PASS" : "FAIL");
        return all_passed ? 0 : 1;
    }
}
