#pragma once

#include "macflash/io_engine.h"

#include <array>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace macflash {

// Exact Qwen4-35B-A3B Q4_0 expert size:
// gate [512, 2048] + up [512, 2048] + down [2048, 512] = 3,145,728 params
// @ 18 bytes / 32 weights = 1,769,472 bytes = 1.6875 MiB = exact 432 * 4096 B.
constexpr size_t kQwen4ExpertQ4Bytes = 1769472;
static_assert((kQwen4ExpertQ4Bytes % 4096) == 0, "Qwen4 Q4_0 expert must be 4KB-aligned");

constexpr uint32_t kQwen4TopK = 8;

// 16-byte Metal-aligned descriptor read directly by moe_q4.metal kernels.
struct ExpertLoc {
    uint32_t is_cold = 0;    // 0 = read from hot_pool_buf, 1 = read from cold_stage_buf
    uint32_t slot_index = 0; // expert slot index in that buffer (each slot = kQwen4ExpertQ4Bytes)
    float    weight = 0.0f;  // normalized router softmax weight
    uint32_t _pad = 0;
};

static_assert(sizeof(ExpertLoc) == 16, "ExpertLoc must be 16 bytes for Metal alignment");

// Fixed-budget Aged-LFU GPU Expert Cache.
// Tracks (layer, expert_id) -> GPU hot pool slot, periodically halves frequency counts
// to adapt to domain shifts, and emits 4KB-aligned ReadRequests for cold-miss streaming.
class AgedLFUExpertCache {
public:
    AgedLFUExpertCache(uint32_t max_gpu_slots,
                       uint64_t age_interval_tokens = 256,
                       size_t expert_bytes = kQwen4ExpertQ4Bytes);

    // Pre-populate a GPU hot slot with (layer, expert_id) (e.g., at startup).
    // Returns assigned GPU slot index, or UINT32_MAX if full.
    uint32_t pin_initial(uint32_t layer, uint32_t expert_id, uint32_t initial_freq = 4);

    // Resolve Top-8 experts for a layer:
    // - Hits get ExpertLoc{0, gpu_slot, weight, 0}
    // - Misses get ExpertLoc{1, cold_slot, weight, 0} and append a ReadRequest into cold_reqs_out
    //   using file_offset_fn(layer, expert_id).
    // If allow_promote is true and a cold expert's frequency exceeds the coldest resident slot,
    // returns the evicted slot index via optional promotions list (caller may copy/DMA into hot pool).
    void resolve_layer_experts(
        uint32_t layer,
        const uint32_t expert_ids[kQwen4TopK],
        const float router_weights[kQwen4TopK],
        ExpertLoc locs_out[kQwen4TopK],
        std::vector<ReadRequest>& cold_reqs_out,
        const std::function<uint64_t(uint32_t layer, uint32_t expert_id)>& file_offset_fn,
        bool allow_promote = false,
        std::vector<std::pair<uint32_t, uint32_t>>* promotions_out = nullptr);

    // Call once per generated token to trigger periodic Aged-LFU decay.
    void on_token_step();

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    double hit_rate_pct() const {
        uint64_t tot = hits_ + misses_;
        return (tot > 0) ? (100.0 * static_cast<double>(hits_) / static_cast<double>(tot)) : 0.0;
    }
    uint32_t used_slots() const { return static_cast<uint32_t>(key_to_slot_.size()); }
    uint32_t max_slots() const { return max_gpu_slots_; }
    void reset_stats() {
        hits_ = 0;
        misses_ = 0;
    }

private:
    static inline uint64_t make_key(uint32_t layer, uint32_t expert_id) {
        return (static_cast<uint64_t>(layer) << 16) | static_cast<uint64_t>(expert_id);
    }

    struct SlotMeta {
        bool occupied = false;
        uint64_t key = 0;
        uint32_t freq = 0;
        uint64_t last_tick = 0;
    };

    uint32_t max_gpu_slots_ = 0;
    uint64_t age_interval_ = 256;
    size_t expert_bytes_ = kQwen4ExpertQ4Bytes;

    uint64_t tick_ = 0;
    uint64_t token_steps_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;

    std::vector<SlotMeta> slots_;
    std::unordered_map<uint64_t, uint32_t> key_to_slot_;
    std::unordered_map<uint64_t, uint32_t> cold_freq_;
};

} // namespace macflash
