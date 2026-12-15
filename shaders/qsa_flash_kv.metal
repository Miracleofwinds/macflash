#include <metal_stdlib>
using namespace metal;

constant uint kHeadDim = 256u;
constant uint kBlockTokens = 64u;
constant uint kGroupSize = 32u;
constant uint kGroupsPerVec = 8u; // 256 / 32

// Exact 36,864-byte (9 * 4096 B) 4KB-aligned Q8_0 sparse KV block for 1 KV head x 64 tokens.
struct KVBlockQ8 {
    char  k_q[kBlockTokens * kHeadDim];        // 16,384 B
    char  v_q[kBlockTokens * kHeadDim];        // 16,384 B
    float k_scale[kBlockTokens * kGroupsPerVec]; // 2,048 B
    float v_scale[kBlockTokens * kGroupsPerVec]; // 2,048 B
};

struct QSAFlashParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint num_blocks; // Number of sparse Top-K blocks staged in kv_blocks buffer
    uint num_steps;  // T = 1 (decode) or T = 4 (MTP verify)
};

// Fused Q8_0 Dequantize + Online-Softmax FlashDecoding over SSD-streamed sparse KV blocks.
// Threadgroup: 4 SIMD groups (128 threads) per (q_head, step t).
// Each SIMD group (32 lanes) owns every 4th block; lane owns elements [g*32 + lane] for g=0..7.
kernel void qsa_flash_kv_q8_decode(
    device const float* q_in          [[buffer(0)]], // [T, num_q_heads, 256]
    device const KVBlockQ8* kv_blocks [[buffer(1)]], // [num_blocks, num_kv_heads]
    device float* out_buf             [[buffer(2)]], // [T, num_q_heads, 256]
    constant QSAFlashParams& p        [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint qh = tgid.x;
    uint t = tgid.y;
    if (qh >= p.num_q_heads || t >= p.num_steps) return;

    uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa_ratio;

    // Load query vector [256] into 8 registers per lane (coalesced across 32 lanes per group)
    uint q_base = (t * p.num_q_heads + qh) * kHeadDim;
    float q_reg[kGroupsPerVec];
    for (uint g = 0u; g < kGroupsPerVec; ++g) {
        q_reg[g] = q_in[q_base + g * kGroupSize + lane];
    }

    const float inv_sqrt_d = rsqrt(float(kHeadDim));
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[kGroupsPerVec];
    for (uint g = 0u; g < kGroupsPerVec; ++g) {
        acc[g] = 0.0f;
    }

    // Stripe sparse blocks across the 4 SIMD groups
    for (uint b = simd_id; b < p.num_blocks; b += 4u) {
        device const KVBlockQ8& blk = kv_blocks[b * p.num_kv_heads + kvh];

        for (uint tok = 0u; tok < kBlockTokens; ++tok) {
            uint vec_base = tok * kHeadDim + lane;
            uint sc_base = tok * kGroupsPerVec;

            float qk = 0.0f;
            for (uint g = 0u; g < kGroupsPerVec; ++g) {
                float ks = blk.k_scale[sc_base + g];
                float kv = float(blk.k_q[vec_base + g * kGroupSize]) * ks;
                qk = fma(q_reg[g], kv, qk);
            }
            float score = simd_sum(qk) * inv_sqrt_d;

            float m_new = max(m_i, score);
            float exp_old = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            float exp_cur = exp(score - m_new);
            l_i = l_i * exp_old + exp_cur;
            m_i = m_new;

            for (uint g = 0u; g < kGroupsPerVec; ++g) {
                float vs = blk.v_scale[sc_base + g];
                float vv = float(blk.v_q[vec_base + g * kGroupSize]) * vs;
                acc[g] = acc[g] * exp_old + exp_cur * vv;
            }
        }
    }

    // Merge 4 SIMD-group partial online-softmax states in threadgroup memory
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][kHeadDim];

    if (lane == 0u) {
        tg_m[simd_id] = m_i;
        tg_l[simd_id] = l_i;
    }
    for (uint g = 0u; g < kGroupsPerVec; ++g) {
        tg_acc[simd_id][g * kGroupSize + lane] = acc[g];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SIMD group 0 performs the final reduction and writes the 256-dim output
    if (simd_id == 0u) {
        float m_global = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - m_global) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - m_global) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - m_global) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - m_global) : 0.0f;
        float l_global = tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3;
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

        uint out_base = (t * p.num_q_heads + qh) * kHeadDim;
        for (uint g = 0u; g < kGroupsPerVec; ++g) {
            uint d = g * kGroupSize + lane;
            float val = tg_acc[0][d] * w0 + tg_acc[1][d] * w1 +
                        tg_acc[2][d] * w2 + tg_acc[3][d] * w3;
            out_buf[out_base + d] = val * inv_l;
        }
    }
}

// =============================================================================
// Memory-First Fused Q4_0 Sparse KV FlashDecoding (-50% SSD IO & Staging RAM)
// 1 KV head x 64 tokens = 18,432 B; 2 KV heads (Qwen4-35B-A3B) = 36,864 B (9x4KB)
// =============================================================================

struct KVBlockQ4 {
    uchar k_q[kBlockTokens * (kHeadDim / 2u)];      // 8,192 B
    uchar v_q[kBlockTokens * (kHeadDim / 2u)];      // 8,192 B
    half  k_scale[kBlockTokens * kGroupsPerVec];    // 1,024 B
    half  v_scale[kBlockTokens * kGroupsPerVec];    // 1,024 B
};

kernel void qsa_flash_kv_q4_decode(
    device const float* q_in          [[buffer(0)]],
    device const KVBlockQ4* kv_blocks [[buffer(1)]],
    device float* out_buf             [[buffer(2)]],
    constant QSAFlashParams& p        [[buffer(3)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint qh = tgid.x;
    uint t = tgid.y;
    if (qh >= p.num_q_heads || t >= p.num_steps) return;

    uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / gqa_ratio;

    uint is_hi = lane >> 4u;
    uint b_in_g = lane & 15u;

    uint q_base = (t * p.num_q_heads + qh) * kHeadDim;
    float q_reg[kGroupsPerVec];
    for (uint g = 0u; g < kGroupsPerVec; ++g) {
        q_reg[g] = q_in[q_base + g * kGroupSize + lane];
    }

    const float inv_sqrt_d = rsqrt(float(kHeadDim));
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[kGroupsPerVec];
    for (uint g = 0u; g < kGroupsPerVec; ++g) {
        acc[g] = 0.0f;
    }

    for (uint b = simd_id; b < p.num_blocks; b += 4u) {
        device const KVBlockQ4& blk = kv_blocks[b * p.num_kv_heads + kvh];

        for (uint tok = 0u; tok < kBlockTokens; ++tok) {
            uint packed_base = tok * (kHeadDim / 2u) + b_in_g;
            uint sc_base = tok * kGroupsPerVec;

            float qk = 0.0f;
            for (uint g = 0u; g < kGroupsPerVec; ++g) {
                uchar pk = blk.k_q[packed_base + g * 16u];
                int qn = (is_hi == 0u) ? int(pk & 0x0Fu) : int(pk >> 4);
                float kv = float(qn - 8) * float(blk.k_scale[sc_base + g]);
                qk = fma(q_reg[g], kv, qk);
            }
            float score = simd_sum(qk) * inv_sqrt_d;

            float m_new = max(m_i, score);
            float exp_old = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            float exp_cur = exp(score - m_new);
            l_i = l_i * exp_old + exp_cur;
            m_i = m_new;

            for (uint g = 0u; g < kGroupsPerVec; ++g) {
                uchar pv = blk.v_q[packed_base + g * 16u];
                int qn = (is_hi == 0u) ? int(pv & 0x0Fu) : int(pv >> 4);
                float vv = float(qn - 8) * float(blk.v_scale[sc_base + g]);
                acc[g] = acc[g] * exp_old + exp_cur * vv;
            }
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][kHeadDim];

    if (lane == 0u) {
        tg_m[simd_id] = m_i;
        tg_l[simd_id] = l_i;
    }
    for (uint g = 0u; g < kGroupsPerVec; ++g) {
        tg_acc[simd_id][g * kGroupSize + lane] = acc[g];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float m_global = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - m_global) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - m_global) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - m_global) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - m_global) : 0.0f;
        float l_global = tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3;
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

        uint out_base = (t * p.num_q_heads + qh) * kHeadDim;
        for (uint g = 0u; g < kGroupsPerVec; ++g) {
            uint d = g * kGroupSize + lane;
            float val = tg_acc[0][d] * w0 + tg_acc[1][d] * w1 +
                        tg_acc[2][d] * w2 + tg_acc[3][d] * w3;
            out_buf[out_base + d] = val * inv_l;
        }
    }
}
