#include "macflash/expert_cache.h"

#include <algorithm>
#include <limits>

namespace macflash {

AgedLFUExpertCache::AgedLFUExpertCache(uint32_t max_gpu_slots,
                                       uint64_t age_interval_tokens,
                                       size_t expert_bytes)
    : max_gpu_slots_(max_gpu_slots),
      age_interval_(std::max<uint64_t>(1, age_interval_tokens)),
      expert_bytes_(expert_bytes),
      slots_(max_gpu_slots) {
    key_to_slot_.reserve(max_gpu_slots * 2 + 16);
}

uint32_t AgedLFUExpertCache::pin_initial(uint32_t layer,
                                         uint32_t expert_id,
                                         uint32_t initial_freq) {
    uint64_t key = make_key(layer, expert_id);
    auto it = key_to_slot_.find(key);
    if (it != key_to_slot_.end()) {
        return it->second;
    }
    uint32_t next_slot = static_cast<uint32_t>(key_to_slot_.size());
    if (next_slot >= max_gpu_slots_) {
        return std::numeric_limits<uint32_t>::max();
    }
    slots_[next_slot] = SlotMeta{true, key, initial_freq, ++tick_};
    key_to_slot_[key] = next_slot;
    return next_slot;
}

void AgedLFUExpertCache::resolve_layer_experts(
    uint32_t layer,
    const uint32_t expert_ids[kQwen4TopK],
    const float router_weights[kQwen4TopK],
    ExpertLoc locs_out[kQwen4TopK],
    std::vector<ReadRequest>& cold_reqs_out,
    const std::function<uint64_t(uint32_t layer, uint32_t expert_id)>& file_offset_fn,
    bool allow_promote,
    std::vector<std::pair<uint32_t, uint32_t>>* promotions_out) {
    uint32_t cold_slot_cursor = 0;

    for (uint32_t k = 0; k < kQwen4TopK; ++k) {
        uint32_t eid = expert_ids[k];
        uint64_t key = make_key(layer, eid);
        auto it = key_to_slot_.find(key);

        if (it != key_to_slot_.end()) {
            uint32_t slot = it->second;
            slots_[slot].freq += 1;
            slots_[slot].last_tick = ++tick_;
            locs_out[k] = ExpertLoc{0u, slot, router_weights[k], 0u};
            ++hits_;
        } else {
            ++misses_;
            uint32_t c_slot = cold_slot_cursor++;
            uint64_t f_off = file_offset_fn(layer, eid);
            cold_reqs_out.push_back(ReadRequest{
                f_off,
                expert_bytes_,
                static_cast<size_t>(c_slot) * expert_bytes_,
            });
            locs_out[k] = ExpertLoc{1u, c_slot, router_weights[k], 0u};

            uint32_t& cf = cold_freq_[key];
            cf += 1;

            if (allow_promote && max_gpu_slots_ > 0) {
                if (key_to_slot_.size() < max_gpu_slots_) {
                    uint32_t dst_slot = static_cast<uint32_t>(key_to_slot_.size());
                    slots_[dst_slot] = SlotMeta{true, key, cf, ++tick_};
                    key_to_slot_[key] = dst_slot;
                    if (promotions_out) promotions_out->push_back({c_slot, dst_slot});
                } else {
                    // Find lowest-frequency (tie-break: oldest tick) victim slot
                    uint32_t victim = 0;
                    uint32_t best_freq = slots_[0].freq;
                    uint64_t best_tick = slots_[0].last_tick;
                    for (uint32_t s = 1; s < max_gpu_slots_; ++s) {
                        if (slots_[s].freq < best_freq ||
                            (slots_[s].freq == best_freq && slots_[s].last_tick < best_tick)) {
                            victim = s;
                            best_freq = slots_[s].freq;
                            best_tick = slots_[s].last_tick;
                        }
                    }
                    if (cf > best_freq) {
                        key_to_slot_.erase(slots_[victim].key);
                        slots_[victim] = SlotMeta{true, key, cf, ++tick_};
                        key_to_slot_[key] = victim;
                        if (promotions_out) promotions_out->push_back({c_slot, victim});
                    }
                }
            }
        }
    }
}

void AgedLFUExpertCache::on_token_step() {
    ++token_steps_;
    if ((token_steps_ % age_interval_) == 0) {
        for (auto& s : slots_) {
            if (s.occupied) {
                s.freq >>= 1;
            }
        }
        for (auto it = cold_freq_.begin(); it != cold_freq_.end();) {
            it->second >>= 1;
            if (it->second == 0) {
                it = cold_freq_.erase(it);
            } else {
                ++it;
            }
        }
    }
}

} // namespace macflash
