// Standalone C++ regression test for MacFlash Patch 13 / 13b:
//   1. Verifies strict RAM budget semantics for -cram 0 / 1 / 16 / -1 with 4 x 2 MiB states.
//   2. Verifies -cram 0 without SSD rejects entries (0 MiB RAM, never unlimited).
//   3. Verifies MFPC0002 compat_hash and expect_draft (MTP on/off) isolation across restarts.

#include "server-slot-sched.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static constexpr size_t MIB = 1024ull * 1024ull;

static server_prompt make_prompt(int seed, size_t n_toks = 64) {
    server_prompt p;
    llama_tokens toks;
    toks.reserve(n_toks);
    for (size_t i = 0; i < n_toks; ++i) {
        toks.push_back((llama_token) (seed * 10000 + (int) i + 1));
    }
    p.tokens = server_tokens(toks, false);
    return p;
}

static bool insert_dummy_state(server_prompt_cache & cache, int seed, size_t main_bytes, size_t drft_bytes = 0) {
    server_prompt p = make_prompt(seed);
    auto * st = cache.alloc(p, main_bytes, drft_bytes);
    if (!st) {
        return false;
    }
    std::memset(st->data.main.data(), (seed & 0xff), st->data.main.size());
    if (!st->data.drft.empty()) {
        std::memset(st->data.drft.data(), ((seed + 7) & 0xff), st->data.drft.size());
    }
    if (st->needs_immediate_spill) {
        cache.update();
    }
    return true;
}

static void clean_dir(const std::filesystem::path & dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
}

int main() {
    const std::filesystem::path base = std::filesystem::temp_directory_path() / "mf_test_patch13_pc";
    std::error_code ec;
    std::filesystem::remove_all(base, ec);

    // 1. Reproduce exact 4-case -cram table with 4 x 2 MiB states + SSD enabled
    struct Case {
        int32_t cram_mib;
        size_t  expect_ram_mib;
        size_t  expect_ssd_entries;
    };
    const Case cases[] = {
        {  0, 0, 4 },
        {  1, 0, 4 },
        { 16, 8, 0 },
        { -1, 8, 0 },
    };

    for (const auto & tc : cases) {
        const auto dir = base / ("cram_" + std::to_string(tc.cram_mib));
        clean_dir(dir);
        server_prompt_cache cache(tc.cram_mib, 262144, dir.string(), 64 * MIB, 0x12345678ull, false);
        for (int i = 1; i <= 4; ++i) {
            const bool ok = insert_dummy_state(cache, i, 2 * MIB, 0);
            if (!ok) {
                std::fprintf(stderr, "FAIL: cram=%d insert %d returned false\n", tc.cram_mib, i);
                return 1;
            }
        }
        cache.update();
        const size_t ram_mib = cache.size() / MIB;
        const size_t ssd_cnt = cache.ssd_entries();
        std::printf("[cram=%3d] RAM=%zu MiB (expect %zu), SSD=%zu entries (expect %zu)\n",
                tc.cram_mib, ram_mib, tc.expect_ram_mib, ssd_cnt, tc.expect_ssd_entries);
        if (ram_mib != tc.expect_ram_mib || ssd_cnt != tc.expect_ssd_entries) {
            std::fprintf(stderr, "FAIL: mismatch for cram=%d\n", tc.cram_mib);
            return 1;
        }
    }

    // 2. Verify -cram 0 WITHOUT SSD rejects entries (0 MiB RAM, never unlimited)
    {
        server_prompt_cache cache_no_ssd(0, 262144, "", 0, 0x12345678ull, false);
        const bool ok = insert_dummy_state(cache_no_ssd, 99, 2 * MIB, 0);
        if (ok || cache_no_ssd.size() != 0 || cache_no_ssd.ssd_entries() != 0) {
            std::fprintf(stderr, "FAIL: cram=0 without SSD should reject (ok=%d ram=%zu)\n",
                    (int) ok, cache_no_ssd.size());
            return 1;
        }
        std::printf("[cram=  0, no-ssd] rejected as expected (RAM=0 MiB, SSD=0)\n");
    }

    // 2b. Verify Patch 14 live dynamic set_ram_limit_mib(0) immediately spills 8 MiB RAM -> SSD
    {
        const auto dir = base / "live_shed";
        clean_dir(dir);
        server_prompt_cache cache(16, 262144, dir.string(), 64 * MIB, 0x55556666ull, false);
        for (int i = 1; i <= 4; ++i) {
            if (!insert_dummy_state(cache, i + 20, 2 * MIB, 0)) {
                std::fprintf(stderr, "FAIL: live_shed insert %d failed\n", i);
                return 1;
            }
        }
        cache.update();
        if (cache.size() / MIB != 8 || cache.ssd_entries() != 0) {
            std::fprintf(stderr, "FAIL: live_shed initial RAM=%zu MiB SSD=%zu\n", cache.size() / MIB, cache.ssd_entries());
            return 1;
        }
        cache.set_ram_limit_mib(0);
        if (cache.size() != 0 || cache.ssd_entries() != 4) {
            std::fprintf(stderr, "FAIL: live_shed after set_ram_limit_mib(0) RAM=%zu SSD=%zu\n", cache.size(), cache.ssd_entries());
            return 1;
        }
        std::printf("[live set_ram_limit_mib(0)] spilled 8 MiB -> 0 MiB RAM, 4 SSD entries\n");
    }

    // 3. Verify MFPC0002 compat_hash & expect_draft (MTP on/off) isolation across restarts
    {
        const auto dir = base / "compat_test";
        clean_dir(dir);
        constexpr uint64_t HASH_V1_MTP = 0xaaaa1111bbbb2222ull;
        constexpr uint64_t HASH_V2_MTP = 0xcccc3333dddd4444ull;

        {
            server_prompt_cache writer(0, 262144, dir.string(), 64 * MIB, HASH_V1_MTP, true);
            const bool ok = insert_dummy_state(writer, 7, 2 * MIB, 256 * 1024);
            writer.update();
            if (!ok || writer.size() != 0 || writer.ssd_entries() != 1) {
                std::fprintf(stderr, "FAIL: compat writer did not spill to SSD\n");
                return 1;
            }
        }

        // Different model version / compat_hash -> must skip without deleting
        {
            server_prompt_cache reader_v2(0, 262144, dir.string(), 64 * MIB, HASH_V2_MTP, true);
            if (reader_v2.ssd_entries() != 0) {
                std::fprintf(stderr, "FAIL: different compat_hash indexed incompatible entry (%zu)\n",
                        reader_v2.ssd_entries());
                return 1;
            }
        }

        // Same compat_hash, MTP toggled OFF (expect_draft=false) -> must skip without deleting
        {
            server_prompt_cache reader_nomtp(0, 262144, dir.string(), 64 * MIB, HASH_V1_MTP, false);
            if (reader_nomtp.ssd_entries() != 0) {
                std::fprintf(stderr, "FAIL: expect_draft=false indexed MTP draft entry (%zu)\n",
                        reader_nomtp.ssd_entries());
                return 1;
            }
        }

        // Matching compat_hash + expect_draft=true -> must index cleanly!
        {
            server_prompt_cache reader_ok(0, 262144, dir.string(), 64 * MIB, HASH_V1_MTP, true);
            if (reader_ok.ssd_entries() != 1) {
                std::fprintf(stderr, "FAIL: matching compat_hash+expect_draft failed to index (%zu)\n",
                        reader_ok.ssd_entries());
                return 1;
            }
        }
        std::printf("[compat MFPC0002] model-version & MTP mismatch skipped safely; matching config indexed=1\n");
    }

    std::filesystem::remove_all(base, ec);
    std::printf("RESULT: ALL_PASS\n");
    return 0;
}
