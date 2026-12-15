#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace macflash {

constexpr uint32_t kQSAHeadDim = 256;
constexpr uint32_t kQSABlockTokens = 64;
constexpr uint32_t kQSAGroupSize = 32;
constexpr uint32_t kQSAGroupsPerVec = kQSAHeadDim / kQSAGroupSize; // 8

// Exact 36,864-byte (9 * 4096 B) 4KB-aligned Q8_0 KV block for 1 KV head x 64 tokens.
struct KVBlockQ8 {
    int8_t k_q[kQSABlockTokens * kQSAHeadDim];          // 16,384 B
    int8_t v_q[kQSABlockTokens * kQSAHeadDim];          // 16,384 B
    float  k_scale[kQSABlockTokens * kQSAGroupsPerVec]; //  2,048 B
    float  v_scale[kQSABlockTokens * kQSAGroupsPerVec]; //  2,048 B
};

static_assert(sizeof(KVBlockQ8) == 36864, "KVBlockQ8 must be exactly 9 * 4096 bytes");
static_assert((sizeof(KVBlockQ8) % 4096) == 0, "KVBlockQ8 must be 4KB page aligned");

// Memory-First Q4_0 Sparse KV block for 1 KV head x 64 tokens (18,432 B).
// Across Qwen4-35B-A3B's 2 KV heads: 2 * 18,432 = 36,864 B = exact 9 * 4096 B (36 KiB, -50% vs Q8_0!).
struct KVBlockQ4 {
    uint8_t  k_q[kQSABlockTokens * (kQSAHeadDim / 2)];     // 8,192 B (low nib 0..15, high nib 16..31)
    uint8_t  v_q[kQSABlockTokens * (kQSAHeadDim / 2)];     // 8,192 B
    uint16_t k_scale[kQSABlockTokens * kQSAGroupsPerVec];  // 1,024 B (IEEE-754 fp16)
    uint16_t v_scale[kQSABlockTokens * kQSAGroupsPerVec];  // 1,024 B (IEEE-754 fp16)
};

static_assert(sizeof(KVBlockQ4) == 18432, "KVBlockQ4 must be 18,432 bytes");
static_assert(((2 * sizeof(KVBlockQ4)) % 4096) == 0,
              "2-KV-head Qwen4 QSA Q4 block must be exact 9 * 4096 bytes (36 KiB)");

struct QSAFlashConfig {
    uint32_t num_q_heads = 24;
    uint32_t num_kv_heads = 4;
};

// Quantize a [64, 256] FP32 K and V pair into a 4KB-aligned KVBlockQ8 or KVBlockQ4.
void quantize_kv_block_q8(const float* k_fp32, const float* v_fp32, KVBlockQ8& out_block);
void quantize_kv_block_q4(const float* k_fp32, const float* v_fp32, KVBlockQ4& out_block);

// CPU FP64 reference implementations consuming the exact same Q8_0 / Q4_0 blocks.
void qsa_flash_kv_cpu_ref(const QSAFlashConfig& cfg,
                          uint32_t num_steps,
                          uint32_t num_blocks,
                          const std::vector<float>& q,
                          const KVBlockQ8* blocks,
                          std::vector<float>& out);

void qsa_flash_kv_q4_cpu_ref(const QSAFlashConfig& cfg,
                             uint32_t num_steps,
                             uint32_t num_blocks,
                             const std::vector<float>& q,
                             const KVBlockQ4* blocks,
                             std::vector<float>& out);

class QSAFlashKVRunner {
public:
    QSAFlashKVRunner();
    ~QSAFlashKVRunner();
    QSAFlashKVRunner(const QSAFlashKVRunner&) = delete;
    QSAFlashKVRunner& operator=(const QSAFlashKVRunner&) = delete;

    bool init(void* mtl_device, const std::string& shader_path, const QSAFlashConfig& cfg);

    // Encode fused Q8_0 sparse KV FlashDecoding onto an existing MTLCommandBuffer.
    void encode_decode(void* mtl_cmd_buf,
                       void* q_buf,
                       void* kv_blocks_buf,
                       size_t kv_blocks_offset,
                       void* out_buf,
                       uint32_t num_blocks,
                       uint32_t num_steps);

    // Encode fused Q4_0 sparse KV FlashDecoding (-50% SSD IO & staging RAM).
    void encode_decode_q4(void* mtl_cmd_buf,
                          void* q_buf,
                          void* kv_blocks_q4_buf,
                          size_t kv_blocks_offset,
                          void* out_buf,
                          uint32_t num_blocks,
                          uint32_t num_steps);

    const QSAFlashConfig& config() const { return cfg_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    QSAFlashConfig cfg_{};
};

} // namespace macflash
