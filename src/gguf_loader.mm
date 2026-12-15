#include "macflash/gguf_loader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace macflash {

GGMLTypeInfo ggml_type_info(uint32_t type_id) {
    switch (static_cast<GGMLType>(type_id)) {
        case GGMLType::F32:     return {"F32",     1,   4};
        case GGMLType::F16:     return {"F16",     1,   2};
        case GGMLType::Q4_0:    return {"Q4_0",    32,  18};
        case GGMLType::Q4_1:    return {"Q4_1",    32,  20};
        case GGMLType::Q5_0:    return {"Q5_0",    32,  22};
        case GGMLType::Q5_1:    return {"Q5_1",    32,  24};
        case GGMLType::Q8_0:    return {"Q8_0",    32,  34};
        case GGMLType::Q8_1:    return {"Q8_1",    32,  36};
        case GGMLType::Q2_K:    return {"Q2_K",    256, 84};
        case GGMLType::Q3_K:    return {"Q3_K",    256, 110};
        case GGMLType::Q4_K:    return {"Q4_K",    256, 144};
        case GGMLType::Q5_K:    return {"Q5_K",    256, 176};
        case GGMLType::Q6_K:    return {"Q6_K",    256, 210};
        case GGMLType::Q8_K:    return {"Q8_K",    256, 292};
        case GGMLType::IQ2_XXS: return {"IQ2_XXS", 256, 66};
        case GGMLType::IQ2_XS:  return {"IQ2_XS",  256, 74};
        case GGMLType::IQ3_XXS: return {"IQ3_XXS", 256, 98};
        case GGMLType::IQ1_S:   return {"IQ1_S",   256, 50};
        case GGMLType::IQ4_NL:  return {"IQ4_NL",  32,  18};
        case GGMLType::IQ3_S:   return {"IQ3_S",   256, 110};
        case GGMLType::IQ2_S:   return {"IQ2_S",   256, 82};
        case GGMLType::IQ4_XS:  return {"IQ4_XS",  256, 136};
        case GGMLType::I8:      return {"I8",      1,   1};
        case GGMLType::I16:     return {"I16",     1,   2};
        case GGMLType::I32:     return {"I32",     1,   4};
        case GGMLType::I64:     return {"I64",     1,   8};
        case GGMLType::F64:     return {"F64",     1,   8};
        case GGMLType::IQ1_M:   return {"IQ1_M",   256, 56};
        case GGMLType::BF16:    return {"BF16",    1,   2};
        default:                return {"UNKNOWN", 1,   0};
    }
}

uint64_t ggml_tensor_byte_size(uint32_t type_id, const std::vector<uint64_t>& dims) {
    if (dims.empty()) return 0;
    GGMLTypeInfo info = ggml_type_info(type_id);
    if (info.type_size == 0) return 0;
    // In GGML, quantization blocks run along ne[0] (dims[0]).
    uint64_t row_blocks = (dims[0] + info.block_size - 1) / info.block_size;
    uint64_t row_bytes = row_blocks * info.type_size;
    uint64_t num_rows = 1;
    for (size_t i = 1; i < dims.size(); ++i) {
        num_rows *= dims[i];
    }
    return row_bytes * num_rows;
}

namespace {

enum GGUFValType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

template <typename T>
bool read_pod(std::ifstream& f, T& out) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_gguf_string(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(f, len)) return false;
    if (len > (1ULL << 28)) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !f.read(&out[0], static_cast<std::streamsize>(len))) return false;
    return true;
}

bool skip_or_read_value(std::ifstream& f, uint32_t vtype, GGUFMetadataValue* dst) {
    GGUFMetadataValue tmp{};
    switch (vtype) {
        case GGUF_TYPE_UINT8:   { uint8_t v = 0;  if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::UInt; tmp.u64 = v; break; }
        case GGUF_TYPE_INT8:    { int8_t v = 0;   if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Int;  tmp.i64 = v; break; }
        case GGUF_TYPE_UINT16:  { uint16_t v = 0; if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::UInt; tmp.u64 = v; break; }
        case GGUF_TYPE_INT16:   { int16_t v = 0;  if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Int;  tmp.i64 = v; break; }
        case GGUF_TYPE_UINT32:  { uint32_t v = 0; if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::UInt; tmp.u64 = v; break; }
        case GGUF_TYPE_INT32:   { int32_t v = 0;  if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Int;  tmp.i64 = v; break; }
        case GGUF_TYPE_FLOAT32: { float v = 0;    if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Float; tmp.f64 = v; break; }
        case GGUF_TYPE_BOOL:    { uint8_t v = 0;  if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Bool; tmp.b = (v != 0); break; }
        case GGUF_TYPE_STRING:  { if (!read_gguf_string(f, tmp.str)) return false; tmp.kind = GGUFMetadataValue::Kind::String; break; }
        case GGUF_TYPE_UINT64:  { uint64_t v = 0; if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::UInt; tmp.u64 = v; break; }
        case GGUF_TYPE_INT64:   { int64_t v = 0;  if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Int;  tmp.i64 = v; break; }
        case GGUF_TYPE_FLOAT64: { double v = 0;   if (!read_pod(f, v)) return false; tmp.kind = GGUFMetadataValue::Kind::Float; tmp.f64 = v; break; }
        case GGUF_TYPE_ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_pod(f, elem_type) || !read_pod(f, count)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_or_read_value(f, elem_type, nullptr)) return false;
            }
            tmp.kind = GGUFMetadataValue::Kind::ArraySkipped;
            break;
        }
        default:
            return false;
    }
    if (dst) *dst = std::move(tmp);
    return true;
}

uint64_t align_up(uint64_t v, uint64_t align) {
    if (align == 0) return v;
    return ((v + align - 1) / align) * align;
}

} // namespace

bool GGUFFile::load(const std::string& path) {
    path_ = path;
    metadata_.clear();
    tensors_.clear();
    version_ = 0;
    alignment_ = 32;
    data_offset_ = 0;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "GGUFFile: cannot open %s\n", path.c_str());
        return false;
    }

    char magic[4] = {};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "GGUFFile: invalid magic in %s\n", path.c_str());
        return false;
    }

    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!read_pod(f, version_) || (version_ != 2 && version_ != 3)) {
        std::fprintf(stderr, "GGUFFile: unsupported version %u\n", version_);
        return false;
    }
    if (!read_pod(f, tensor_count) || !read_pod(f, kv_count)) {
        return false;
    }

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        GGUFMetadataValue val;
        if (!read_gguf_string(f, key) || !read_pod(f, vtype) || !skip_or_read_value(f, vtype, &val)) {
            std::fprintf(stderr, "GGUFFile: failed reading metadata kv %llu\n",
                         static_cast<unsigned long long>(i));
            return false;
        }
        metadata_[std::move(key)] = std::move(val);
    }

    alignment_ = get_uint("general.alignment", 32);
    if (alignment_ == 0) alignment_ = 32;

    tensors_.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GGUFTensorInfo ti{};
        uint32_t n_dims = 0;
        if (!read_gguf_string(f, ti.name) || !read_pod(f, n_dims) || n_dims > 8) {
            return false;
        }
        ti.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!read_pod(f, ti.dims[d])) return false;
        }
        if (!read_pod(f, ti.type_id) || !read_pod(f, ti.rel_offset)) {
            return false;
        }
        ti.byte_size = ggml_tensor_byte_size(ti.type_id, ti.dims);
        tensors_.push_back(std::move(ti));
    }

    std::streampos pos = f.tellg();
    if (pos < 0) return false;
    data_offset_ = align_up(static_cast<uint64_t>(pos), alignment_);

    for (auto& ti : tensors_) {
        ti.file_offset = data_offset_ + ti.rel_offset;
    }
    return true;
}

std::string GGUFFile::get_string(const std::string& key, const std::string& def) const {
    auto it = metadata_.find(key);
    if (it != metadata_.end() && it->second.kind == GGUFMetadataValue::Kind::String) {
        return it->second.str;
    }
    return def;
}

uint64_t GGUFFile::get_uint(const std::string& key, uint64_t def) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) return def;
    if (it->second.kind == GGUFMetadataValue::Kind::UInt) return it->second.u64;
    if (it->second.kind == GGUFMetadataValue::Kind::Int && it->second.i64 >= 0) {
        return static_cast<uint64_t>(it->second.i64);
    }
    return def;
}

double GGUFFile::get_float(const std::string& key, double def) const {
    auto it = metadata_.find(key);
    if (it != metadata_.end() && it->second.kind == GGUFMetadataValue::Kind::Float) {
        return it->second.f64;
    }
    return def;
}

PlacementTier classify_qwen4_tensor(const std::string& name) {
    // Pure single-row token-ID lookup tables (20B Engram + token_embd) stay on NVMe SSD
    // with F_NOCACHE / MTLIOCommandQueue + bounded Zipf LRU (0 OS page cache).
    if (name.find("per_layer_token_embd") != std::string::npos ||
        name.find("token_embd") != std::string::npos ||
        name.find("engram") != std::string::npos) {
        return PlacementTier::Tier2EngramSSD;
    }
    if (name.find("_exps.") != std::string::npos &&
        name.find("_shexp") == std::string::npos) {
        return PlacementTier::Tier2MoEPool;
    }
    return PlacementTier::Tier1PinnedGPU;
}

PlacementPlan plan_qwen4_placement(const GGUFFile& main_gguf,
                                   const GGUFFile* ple_gguf,
                                   uint64_t gpu_working_set_bytes,
                                   uint64_t engram_zipf_budget_bytes) {
    PlacementPlan plan{};
    plan.architecture = main_gguf.get_string("general.architecture", "qwen4moe");
    const std::string prefix = plan.architecture + ".";
    plan.num_layers = main_gguf.get_uint(prefix + "block_count", 40);
    plan.num_experts = main_gguf.get_uint(prefix + "expert_count", 256);
    plan.experts_used = main_gguf.get_uint(prefix + "expert_used_count", 8);
    plan.gpu_working_set_bytes = gpu_working_set_bytes;

    auto ingest = [&](const GGUFFile& gf) {
        for (const auto& t : gf.tensors()) {
            PlacementTier tier = classify_qwen4_tensor(t.name);
            plan.tensors.push_back(TensorPlacement{
                t.name, gf.path(), t.file_offset, t.byte_size, t.type_id, tier
            });
            plan.total_model_bytes += t.byte_size;
            if (tier == PlacementTier::Tier1PinnedGPU) {
                plan.tier1_pinned_bytes += t.byte_size;
            } else if (tier == PlacementTier::Tier2MoEPool) {
                plan.total_moe_bytes += t.byte_size;
            } else {
                plan.engram_ssd_bytes += t.byte_size;
            }
        }
    };

    ingest(main_gguf);
    if (ple_gguf != nullptr) {
        ingest(*ple_gguf);
    }

    // Memory-first Apple Silicon runtime scratch budgets for Qwen4-35B-A3B:
    // - 30 DeltaNet layers x [Hv=32, 128, 128] FP16 stored state = 30 MiB (-50% vs FP32)
    // - Q4_0 QSA sparse KV ring (1.2 MiB) + 4-slot cold-expert ring (27 MiB) = 32 MiB
    // - Engram + TokenEmbd Zipf LRU cache = 64 MiB default (62% hit @ 0.106 ms)
    // - Activations + Metal allocator headroom = 160 MiB
    uint64_t deltanet_layers = (plan.num_layers * 3) / 4;
    plan.deltanet_state_bytes = deltanet_layers * 32ULL * 128ULL * 128ULL * sizeof(uint16_t);
    plan.qsa_kv_stage_bytes = 32ULL * 1024ULL * 1024ULL;
    plan.engram_zipf_cache_bytes = (plan.engram_ssd_bytes > 0) ? engram_zipf_budget_bytes : 0;
    plan.activation_scratch_bytes = 160ULL * 1024ULL * 1024ULL;

    uint64_t fixed_resident = plan.tier1_pinned_bytes +
                              plan.deltanet_state_bytes +
                              plan.qsa_kv_stage_bytes +
                              plan.engram_zipf_cache_bytes +
                              plan.activation_scratch_bytes;

    plan.total_expert_slots = plan.num_layers * plan.num_experts;

    if (fixed_resident < gpu_working_set_bytes && plan.total_moe_bytes > 0) {
        uint64_t avail_for_moe = gpu_working_set_bytes - fixed_resident;
        if (avail_for_moe >= plan.total_moe_bytes) {
            plan.moe_gpu_pool_bytes = plan.total_moe_bytes;
            plan.moe_cold_ssd_bytes = 0;
            plan.hot_expert_slots = plan.total_expert_slots;
        } else {
            uint64_t bytes_per_expert = (plan.total_expert_slots > 0)
                                            ? (plan.total_moe_bytes / plan.total_expert_slots)
                                            : 1;
            plan.hot_expert_slots = avail_for_moe / std::max<uint64_t>(1, bytes_per_expert);
            plan.moe_gpu_pool_bytes = plan.hot_expert_slots * bytes_per_expert;
            plan.moe_cold_ssd_bytes = plan.total_moe_bytes - plan.moe_gpu_pool_bytes;
        }
        plan.hot_expert_ratio_pct =
            (plan.total_expert_slots > 0)
                ? (100.0 * static_cast<double>(plan.hot_expert_slots) /
                   static_cast<double>(plan.total_expert_slots))
                : 100.0;
    }

    plan.total_resident_bytes = fixed_resident + plan.moe_gpu_pool_bytes;
    plan.fits_zero_swap = (plan.total_resident_bytes <= gpu_working_set_bytes);
    plan.predicted_swap_bytes = plan.fits_zero_swap
                                    ? 0
                                    : (plan.total_resident_bytes - gpu_working_set_bytes);
    return plan;
}

static double to_gib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
}

static double to_mib(uint64_t b) {
    return static_cast<double>(b) / (1024.0 * 1024.0);
}

void print_placement_plan(const PlacementPlan& p) {
    std::printf("=== MacFlash 24GB 3-Tier Placement Plan ===\n");
    std::printf("Architecture: %s | Layers: %llu | Experts: %llu (Top-%llu)\n",
                p.architecture.c_str(),
                static_cast<unsigned long long>(p.num_layers),
                static_cast<unsigned long long>(p.num_experts),
                static_cast<unsigned long long>(p.experts_used));
    std::printf("Total Model Size on Disk:       %7.2f GiB (%zu tensors)\n",
                to_gib(p.total_model_bytes), p.tensors.size());
    std::printf("Target GPU Working Set Budget:  %7.2f GiB\n\n", to_gib(p.gpu_working_set_bytes));

    std::printf("  [Tier 1] Pinned GPU Weights:  %7.2f GiB (Attn/DeltaNet/SharedExp/Router/LMHead)\n",
                to_gib(p.tier1_pinned_bytes));
    std::printf("  [Tier 1] Runtime Buffers:     %7.2f MiB (FP16-DN %.0f + Stage %.0f + ZipfLRU %.0f + Scratch %.0f)\n",
                to_mib(p.deltanet_state_bytes + p.qsa_kv_stage_bytes +
                       p.engram_zipf_cache_bytes + p.activation_scratch_bytes),
                to_mib(p.deltanet_state_bytes),
                to_mib(p.qsa_kv_stage_bytes),
                to_mib(p.engram_zipf_cache_bytes),
                to_mib(p.activation_scratch_bytes));
    std::printf("  [Tier 2a] MoE Aged-LFU Pool:  %7.2f GiB in GPU (%llu / %llu slots = %.1f%% hot)\n",
                to_gib(p.moe_gpu_pool_bytes),
                static_cast<unsigned long long>(p.hot_expert_slots),
                static_cast<unsigned long long>(p.total_expert_slots),
                p.hot_expert_ratio_pct);
    std::printf("            MoE Cold Tail SSD:  %7.2f GiB (streamed via MTLIOCommandQueue)\n",
                to_gib(p.moe_cold_ssd_bytes));
    std::printf("  [Tier 2b] SSD Lookup Tables:  %7.2f GiB (20B Engram + TokenEmbd; 0 OS page cache)\n\n",
                to_gib(p.engram_ssd_bytes));

    std::printf("Total Resident Footprint:       %7.2f GiB / %.2f GiB budget\n",
                to_gib(p.total_resident_bytes), to_gib(p.gpu_working_set_bytes));
    std::printf("Predicted macOS Swap Delta:     %7.2f MiB -> %s\n",
                to_mib(p.predicted_swap_bytes),
                p.fits_zero_swap ? "ZERO-SWAP FIT (PASS)" : "EXCEEDS BUDGET (FAIL)");
}

// -----------------------------------------------------------------------------
// Synthetic Qwen4-35B-A3B GGUF v3 Writer (for self-test without 30GB download)
// -----------------------------------------------------------------------------

namespace {

template <typename T>
void write_pod(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

void write_gguf_str(std::ofstream& f, const std::string& s) {
    uint64_t len = s.size();
    write_pod(f, len);
    if (len > 0) f.write(s.data(), static_cast<std::streamsize>(len));
}

void write_kv_str(std::ofstream& f, const std::string& k, const std::string& v) {
    write_gguf_str(f, k);
    uint32_t t = GGUF_TYPE_STRING;
    write_pod(f, t);
    write_gguf_str(f, v);
}

void write_kv_u32(std::ofstream& f, const std::string& k, uint32_t v) {
    write_gguf_str(f, k);
    uint32_t t = GGUF_TYPE_UINT32;
    write_pod(f, t);
    write_pod(f, v);
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type_id;
};

} // namespace

bool write_synthetic_qwen4_gguf(const std::string& path) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    // Exact Qwen4-35B-A3B Q4_0 tensor descriptors (40 layers + 20B Engram PLE)
    std::vector<SynthTensor> tensors;
    tensors.push_back({"token_embd.weight", {2048, 248320}, static_cast<uint32_t>(GGMLType::Q4_0)});
    tensors.push_back({"output.weight", {2048, 248320}, static_cast<uint32_t>(GGMLType::Q4_0)});
    tensors.push_back({"output_norm.weight", {2048}, static_cast<uint32_t>(GGMLType::F32)});
    // 20B Engram / Per-Layer Token Embedding table (Q4_0 ~11.5 GiB on disk)
    tensors.push_back({"per_layer_token_embd.weight", {2048, 10000000}, static_cast<uint32_t>(GGMLType::Q4_0)});

    for (uint32_t l = 0; l < 40; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back({p + "attn_norm.weight", {2048}, static_cast<uint32_t>(GGMLType::F32)});
        tensors.push_back({p + "ffn_norm.weight", {2048}, static_cast<uint32_t>(GGMLType::F32)});
        if ((l % 4) != 3) {
            // Gated DeltaNet layer (Hk=16, Hv=32, D=128)
            tensors.push_back({p + "ssm_in.weight", {2048, 8192}, static_cast<uint32_t>(GGMLType::Q4_0)});
            tensors.push_back({p + "ssm_out.weight", {4096, 2048}, static_cast<uint32_t>(GGMLType::Q4_0)});
        } else {
            // QSA Sparse Attention layer (Hq=16, Hkv=2, D=256)
            tensors.push_back({p + "attn_q.weight", {2048, 4096}, static_cast<uint32_t>(GGMLType::Q4_0)});
            tensors.push_back({p + "attn_k.weight", {2048, 512}, static_cast<uint32_t>(GGMLType::Q4_0)});
            tensors.push_back({p + "attn_v.weight", {2048, 512}, static_cast<uint32_t>(GGMLType::Q4_0)});
            tensors.push_back({p + "attn_output.weight", {4096, 2048}, static_cast<uint32_t>(GGMLType::Q4_0)});
        }
        // Router + Shared Expert (inter=512)
        tensors.push_back({p + "ffn_gate_inp.weight", {2048, 256}, static_cast<uint32_t>(GGMLType::F16)});
        tensors.push_back({p + "ffn_gate_shexp.weight", {2048, 512}, static_cast<uint32_t>(GGMLType::Q4_0)});
        tensors.push_back({p + "ffn_up_shexp.weight", {2048, 512}, static_cast<uint32_t>(GGMLType::Q4_0)});
        tensors.push_back({p + "ffn_down_shexp.weight", {512, 2048}, static_cast<uint32_t>(GGMLType::Q4_0)});
        // 256 Routed MoE Experts (inter=512, hidden=2048)
        tensors.push_back({p + "ffn_gate_exps.weight", {2048, 512, 256}, static_cast<uint32_t>(GGMLType::Q4_0)});
        tensors.push_back({p + "ffn_up_exps.weight", {2048, 512, 256}, static_cast<uint32_t>(GGMLType::Q4_0)});
        tensors.push_back({p + "ffn_down_exps.weight", {512, 2048, 256}, static_cast<uint32_t>(GGMLType::Q4_0)});
    }

    f.write("GGUF", 4);
    uint32_t version = 3;
    uint64_t tensor_count = tensors.size();
    uint64_t kv_count = 7;
    write_pod(f, version);
    write_pod(f, tensor_count);
    write_pod(f, kv_count);

    write_kv_str(f, "general.architecture", "qwen4moe");
    write_kv_u32(f, "general.alignment", 4096);
    write_kv_u32(f, "qwen4moe.block_count", 40);
    write_kv_u32(f, "qwen4moe.embedding_length", 2048);
    write_kv_u32(f, "qwen4moe.expert_count", 256);
    write_kv_u32(f, "qwen4moe.expert_used_count", 8);
    write_kv_u32(f, "qwen4moe.expert_feed_forward_length", 512);

    uint64_t rel_offset = 0;
    for (const auto& t : tensors) {
        write_gguf_str(f, t.name);
        uint32_t nd = static_cast<uint32_t>(t.dims.size());
        write_pod(f, nd);
        for (uint64_t d : t.dims) write_pod(f, d);
        write_pod(f, t.type_id);
        write_pod(f, rel_offset);
        rel_offset = align_up(rel_offset + ggml_tensor_byte_size(t.type_id, t.dims), 4096);
    }

    // Pad header up to 4096-byte alignment and write a 4KB sentinel payload
    std::streampos pos = f.tellp();
    uint64_t aligned = align_up(static_cast<uint64_t>(pos), 4096);
    std::vector<char> pad(static_cast<size_t>(aligned - static_cast<uint64_t>(pos)) + 4096, 0);
    f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    return static_cast<bool>(f);
}

} // namespace macflash
