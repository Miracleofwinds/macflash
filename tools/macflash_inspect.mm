#include "macflash/gguf_loader.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

using namespace macflash;

namespace {

double to_gib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
}

uint64_t gib_to_bytes(double g) {
    return static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0);
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string model_path;
    std::string ple_path;
    std::string profile = "balanced"; // Default: 10.0 GiB (leaves 14 GB free on a 24 GB Mac!)
    double custom_budget_gb = -1.0;
    double ram_gb = 24.0;
    uint64_t engram_cache_mb = 64;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        } else if (std::strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
            ple_path = argv[++i];
        } else if (std::strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            profile = argv[++i];
        } else if (std::strcmp(argv[i], "--budget-gb") == 0 && i + 1 < argc) {
            custom_budget_gb = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--ram-gb") == 0 && i + 1 < argc) {
            ram_gb = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--engram-cache-mb") == 0 && i + 1 < argc) {
            engram_cache_mb = static_cast<uint64_t>(std::atoll(argv[++i]));
        } else if (argv[i][0] != '-') {
            model_path = argv[i];
        }
    }

    uint64_t max_gpu_bytes = gib_to_bytes(ram_gb * 0.74);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev && ram_gb == 24.0) {
            max_gpu_bytes = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
        }
    }

    uint64_t budget_bytes = gib_to_bytes(10.0); // balanced default
    if (custom_budget_gb > 0.0) {
        budget_bytes = gib_to_bytes(custom_budget_gb);
    } else if (profile == "eco") {
        budget_bytes = gib_to_bytes(8.0);
    } else if (profile == "balanced") {
        budget_bytes = gib_to_bytes(10.0);
    } else if (profile == "comfort") {
        budget_bytes = gib_to_bytes(12.0);
    } else if (profile == "max") {
        budget_bytes = max_gpu_bytes;
    }

    if (self_test) {
        const std::string tmp = "/tmp/macflash_test_qwen4.gguf";
        if (!write_synthetic_qwen4_gguf(tmp)) {
            std::fprintf(stderr, "ERROR: write_synthetic_qwen4_gguf failed\n");
            return 1;
        }

        GGUFFile gf;
        bool ok = gf.load(tmp);
        ::unlink(tmp.c_str());

        if (!ok) {
            std::fprintf(stderr, "ERROR: GGUFFile::load failed on synthetic Qwen4 GGUF\n");
            return 1;
        }

        // Print default 10 GiB (Balanced) plan in detail
        PlacementPlan default_plan = plan_qwen4_placement(
            gf, nullptr, gib_to_bytes(10.0), engram_cache_mb * 1024ULL * 1024ULL);
        print_placement_plan(default_plan);

        // Print multi-profile Memory-First comparison table
        struct ProfileRow {
            const char* name;
            uint64_t budget;
        };
        const std::vector<ProfileRow> rows = {
            {"eco (16GB+ Mac)",      gib_to_bytes(8.0)},
            {"balanced (DEFAULT)",   gib_to_bytes(10.0)},
            {"comfort",              gib_to_bytes(12.0)},
            {"max (ceiling)",        max_gpu_bytes},
        };

        std::printf("\n=== Memory-First Profile Matrix (28.74 GiB Q4_0 Qwen4-35B-A3B on 24 GB Mac) ===\n");
        std::printf("  %-20s | %9s | %11s | %15s | %10s | %10s | %6s\n",
                    "Profile", "RAM Used", "Free (24GB)", "MoE Hot Slots", "Cold SSD", "Pred Swap", "Status");
        std::printf("  %-20s-+-%9s-+-%11s-+-%15s-+-%10s-+-%10s-+-%6s\n",
                    "--------------------", "---------", "-----------", "---------------",
                    "----------", "----------", "------");

        bool all_pass = (gf.version() == 3) &&
                        (default_plan.architecture == "qwen4moe") &&
                        (default_plan.num_layers == 40) &&
                        (default_plan.num_experts == 256) &&
                        (default_plan.experts_used == 8) &&
                        ((default_plan.tier1_pinned_bytes + default_plan.deltanet_state_bytes +
                          default_plan.qsa_kv_stage_bytes + default_plan.engram_zipf_cache_bytes +
                          default_plan.activation_scratch_bytes) <= gib_to_bytes(1.25));

        for (const auto& r : rows) {
            PlacementPlan p = plan_qwen4_placement(
                gf, nullptr, r.budget, engram_cache_mb * 1024ULL * 1024ULL);
            double used_g = to_gib(p.total_resident_bytes);
            double free_g = std::max(0.0, 24.0 - used_g);
            std::printf("  %-20s | %6.2f GiB | %8.2f GB | %5llu (%5.1f%%) | %7.2f GiB | %7.2f MiB | %s\n",
                        r.name,
                        used_g,
                        free_g,
                        static_cast<unsigned long long>(p.hot_expert_slots),
                        p.hot_expert_ratio_pct,
                        to_gib(p.moe_cold_ssd_bytes),
                        static_cast<double>(p.predicted_swap_bytes) / (1024.0 * 1024.0),
                        p.fits_zero_swap ? "PASS" : "FAIL");
            all_pass = all_pass && p.fits_zero_swap && (p.predicted_swap_bytes == 0) && (p.hot_expert_slots > 0);
        }

        std::printf("\nGGUF v3 Memory-First Self-Test: %s\n", all_pass ? "PASS" : "FAIL");
        return all_pass ? 0 : 1;
    }

    if (model_path.empty()) {
        std::printf("Usage: macflash_inspect <model.gguf> [--ple <engram.gguf>] [--profile eco|balanced|comfort|max] [--budget-gb 10]\n");
        std::printf("       macflash_inspect --self-test\n");
        return 1;
    }

    GGUFFile main_gf;
    if (!main_gf.load(model_path)) return 1;

    GGUFFile ple_gf;
    const GGUFFile* ple_ptr = nullptr;
    if (!ple_path.empty()) {
        if (!ple_gf.load(ple_path)) return 1;
        ple_ptr = &ple_gf;
    }

    PlacementPlan plan = plan_qwen4_placement(
        main_gf, ple_ptr, budget_bytes, engram_cache_mb * 1024ULL * 1024ULL);
    print_placement_plan(plan);
    return plan.fits_zero_swap ? 0 : 2;
}
