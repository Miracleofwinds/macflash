#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace macflash {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

struct GGMLTypeInfo {
    const char* name;
    uint32_t block_size;
    uint32_t type_size;
};

GGMLTypeInfo ggml_type_info(uint32_t type_id);
uint64_t ggml_tensor_byte_size(uint32_t type_id, const std::vector<uint64_t>& dims);

struct GGUFMetadataValue {
    enum class Kind { Int, UInt, Float, Bool, String, ArraySkipped };
    Kind kind = Kind::ArraySkipped;
    int64_t i64 = 0;
    uint64_t u64 = 0;
    double f64 = 0.0;
    bool b = false;
    std::string str;
};

struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type_id = 0;
    uint64_t rel_offset = 0;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
};

class GGUFFile {
public:
    bool load(const std::string& path);

    uint32_t version() const { return version_; }
    uint64_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    const std::string& path() const { return path_; }

    const std::unordered_map<std::string, GGUFMetadataValue>& metadata() const { return metadata_; }
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }

    std::string get_string(const std::string& key, const std::string& def = "") const;
    uint64_t get_uint(const std::string& key, uint64_t def = 0) const;
    double get_float(const std::string& key, double def = 0.0) const;

private:
    std::string path_;
    uint32_t version_ = 0;
    uint64_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GGUFMetadataValue> metadata_;
    std::vector<GGUFTensorInfo> tensors_;
};

enum class PlacementTier {
    Tier1PinnedGPU, // Attention, DeltaNet, Shared Expert, Router, Embeddings, LM Head
    Tier2MoEPool,   // Routed MoE Experts (_exps.weight): Aged-LFU GPU pool + Cold NVMe streaming
    Tier2EngramSSD, // 20B Per-Layer Token Embedding (Engram): F_NOCACHE / MTLIO + bounded Zipf LRU
};

struct TensorPlacement {
    std::string name;
    std::string source_path;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    uint32_t type_id = 0;
    PlacementTier tier = PlacementTier::Tier1PinnedGPU;
};

struct PlacementPlan {
    std::string architecture;
    uint64_t num_layers = 0;
    uint64_t num_experts = 0;
    uint64_t experts_used = 0;
    uint64_t total_model_bytes = 0;

    uint64_t gpu_working_set_bytes = 0;
    uint64_t tier1_pinned_bytes = 0;
    uint64_t total_moe_bytes = 0;
    uint64_t engram_ssd_bytes = 0;

    // Reserved runtime budgets inside GPU working set
    uint64_t deltanet_state_bytes = 0;
    uint64_t qsa_kv_stage_bytes = 0;
    uint64_t engram_zipf_cache_bytes = 0;
    uint64_t activation_scratch_bytes = 0;

    // Computed MoE Aged-LFU GPU pool vs Cold SSD spill
    uint64_t moe_gpu_pool_bytes = 0;
    uint64_t moe_cold_ssd_bytes = 0;
    uint64_t total_expert_slots = 0;
    uint64_t hot_expert_slots = 0;
    double hot_expert_ratio_pct = 0.0;

    uint64_t total_resident_bytes = 0;
    uint64_t predicted_swap_bytes = 0;
    bool fits_zero_swap = false;

    std::vector<TensorPlacement> tensors;
};

PlacementTier classify_qwen4_tensor(const std::string& name);

PlacementPlan plan_qwen4_placement(const GGUFFile& main_gguf,
                                   const GGUFFile* ple_gguf,
                                   uint64_t gpu_working_set_bytes,
                                   uint64_t engram_zipf_budget_bytes = 64ULL * 1024ULL * 1024ULL);

void print_placement_plan(const PlacementPlan& plan);

// Synthesizes a valid GGUF v3 file with exact Qwen4-35B-A3B Q4_0 metadata + tensor table
// (header + small aligned payload) for unit testing without requiring a 30GB download.
bool write_synthetic_qwen4_gguf(const std::string& path);

} // namespace macflash
