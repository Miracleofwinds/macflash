#pragma once

#include "macflash/expert_cache.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace macflash {

constexpr uint32_t kQwen4HiddenSize = 2048;
constexpr uint32_t kQwen4InterSize = 512;
constexpr uint32_t kQwen4GateBlocks = kQwen4InterSize * (kQwen4HiddenSize / 32); // 32,768
constexpr uint32_t kQwen4UpBlocks   = kQwen4InterSize * (kQwen4HiddenSize / 32); // 32,768
constexpr uint32_t kQwen4DownBlocks = kQwen4HiddenSize * (kQwen4InterSize / 32); // 32,768
constexpr uint32_t kQwen4BlocksPerExpert = kQwen4GateBlocks + kQwen4UpBlocks + kQwen4DownBlocks; // 98,304

// Exact GGUF GGML_TYPE_Q4_0 binary layout (18 bytes per 32 weights)
struct BlockQ4_0 {
    uint16_t d;      // IEEE-754 float16 scale
    uint8_t  qs[16]; // low nibble = weights 0..15, high nibble = weights 16..31; val = (nib - 8) * d
};

static_assert(sizeof(BlockQ4_0) == 18, "Exact GGUF Q4_0 block size");
static_assert(kQwen4BlocksPerExpert * sizeof(BlockQ4_0) == kQwen4ExpertQ4Bytes,
              "Expert block count must match kQwen4ExpertQ4Bytes");

// Quantize a contiguous FP32 matrix (multiple of 32 elements) to exact GGUF BlockQ4_0.
void quantize_matrix_q4_0(const float* src, size_t n_elems, BlockQ4_0* dst);

// Decode a single BlockQ4_0 scale from IEEE-754 float16 to float32.
float fp16_to_fp32(uint16_t h);

// CPU FP64 reference implementation consuming the exact same BlockQ4_0 hot & cold buffers.
// x: [num_steps, 2048]
// locs: [active_k]
// y_out: [num_steps, 2048]
void moe_q4_cpu_fp64_ref(uint32_t active_k,
                         uint32_t num_steps,
                         const std::vector<float>& x,
                         const BlockQ4_0* hot_pool,
                         const BlockQ4_0* cold_stage,
                         const ExpertLoc* locs,
                         std::vector<float>& y_out);

class MoEQ4MetalRunner {
public:
    MoEQ4MetalRunner();
    ~MoEQ4MetalRunner();
    MoEQ4MetalRunner(const MoEQ4MetalRunner&) = delete;
    MoEQ4MetalRunner& operator=(const MoEQ4MetalRunner&) = delete;

    bool init(void* mtl_device, const std::string& shader_path, uint32_t max_active_k = 16, uint32_t max_steps = 4);

    // Unfused baseline: 1 GEMV dispatch per projection per expert per token + SwiGLU + weighted add.
    void encode_unfused(void* mtl_cmd_buf,
                        void* x_buf,
                        void* hot_pool_buf,
                        void* cold_stage_buf,
                        const ExpertLoc* locs_host,
                        void* locs_buf,
                        size_t locs_offset_bytes,
                        void* y_buf,
                        uint32_t active_k,
                        uint32_t num_steps);

    // Fused 2-dispatch Top-K SwiGLU MoE (handles hot + cold experts zero-copy, T=1..4 MTP).
    void encode_fused(void* mtl_cmd_buf,
                      void* x_buf,
                      void* hot_pool_buf,
                      void* cold_stage_buf,
                      void* locs_buf,
                      size_t locs_offset_bytes,
                      void* y_buf,
                      uint32_t active_k,
                      uint32_t num_steps);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace macflash
