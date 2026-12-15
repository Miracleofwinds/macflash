#include <metal_stdlib>
using namespace metal;

constant uint kHiddenSize = 2048u;
constant uint kInterSize = 512u;
constant uint kBlocksPerHidden = kHiddenSize / 32u; // 64
constant uint kBlocksPerInter = kInterSize / 32u;   // 16
constant uint kGateBlocks = kInterSize * kBlocksPerHidden;  // 32,768
constant uint kUpBlocks   = kInterSize * kBlocksPerHidden;  // 32,768
constant uint kDownBlocks = kHiddenSize * kBlocksPerInter;  // 32,768
constant uint kBlocksPerExpert = kGateBlocks + kUpBlocks + kDownBlocks; // 98,304 (1,769,472 B)

// Exact GGUF GGML_TYPE_Q4_0 layout (18 bytes per 32 weights)
struct BlockQ4_0 {
    half  d;
    uchar qs[16];
};

// Matches macflash::ExpertLoc (16 bytes)
struct ExpertLoc {
    uint  is_cold;    // 0 = hot_pool, 1 = cold_stage
    uint  slot_index; // expert slot index inside that buffer
    float weight;     // router weight
    uint  _pad;
};

struct MoEParams {
    uint active_k;    // 8 (routed) or 9 (8 routed + 1 shared expert)
    uint num_steps;   // T = 1..4 (MTP verify)
    uint expert_idx;  // Used only by unfused kernels
    uint step_idx;    // Used only by unfused kernels
    uint out_dim;     // Used only by unfused GEMV
    uint in_blocks;   // Used only by unfused GEMV
    uint part_offset; // Block offset within expert (0=gate, 32768=up, 65536=down)
    float scale_w;    // Used only by unfused weighted add
};

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Compute dot(block_q4_0, x[0..31]) for T=1 or T=1..4 with ZERO register spilling
// (streams 1 uchar4 -> 1 float4 at a time, using explicit scalar accumulators).
inline void dot_block_q4_t1(device const BlockQ4_0& blk,
                            device const float4* x_base,
                            uint block_idx,
                            thread float& acc0)
{
    float d = float(blk.d);
    device const float4* x0 = x_base + block_idx * 8u;
    float s0 = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        uchar b0 = blk.qs[j * 4u + 0u];
        uchar b1 = blk.qs[j * 4u + 1u];
        uchar b2 = blk.qs[j * 4u + 2u];
        uchar b3 = blk.qs[j * 4u + 3u];
        float4 wlo = float4(float(int(b0 & 0x0Fu) - 8), float(int(b1 & 0x0Fu) - 8),
                            float(int(b2 & 0x0Fu) - 8), float(int(b3 & 0x0Fu) - 8));
        float4 whi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                            float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
        s0 += dot(wlo, x0[j]) + dot(whi, x0[4u + j]);
    }
    acc0 = fma(s0, d, acc0);
}

inline void dot_block_q4_t4(device const BlockQ4_0& blk,
                            device const float4* x_base,
                            uint x_stride_f4,
                            uint block_idx,
                            thread float& acc0,
                            thread float& acc1,
                            thread float& acc2,
                            thread float& acc3)
{
    float d = float(blk.d);
    uint x_off = block_idx * 8u;
    device const float4* x0 = x_base + 0u * x_stride_f4 + x_off;
    device const float4* x1 = x_base + 1u * x_stride_f4 + x_off;
    device const float4* x2 = x_base + 2u * x_stride_f4 + x_off;
    device const float4* x3 = x_base + 3u * x_stride_f4 + x_off;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        uchar b0 = blk.qs[j * 4u + 0u];
        uchar b1 = blk.qs[j * 4u + 1u];
        uchar b2 = blk.qs[j * 4u + 2u];
        uchar b3 = blk.qs[j * 4u + 3u];
        float4 wlo = float4(float(int(b0 & 0x0Fu) - 8), float(int(b1 & 0x0Fu) - 8),
                            float(int(b2 & 0x0Fu) - 8), float(int(b3 & 0x0Fu) - 8));
        float4 whi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                            float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
        s0 += dot(wlo, x0[j]) + dot(whi, x0[4u + j]);
        s1 += dot(wlo, x1[j]) + dot(whi, x1[4u + j]);
        s2 += dot(wlo, x2[j]) + dot(whi, x2[4u + j]);
        s3 += dot(wlo, x3[j]) + dot(whi, x3[4u + j]);
    }
    acc0 = fma(s0, d, acc0);
    acc1 = fma(s1, d, acc1);
    acc2 = fma(s2, d, acc2);
    acc3 = fma(s3, d, acc3);
}

// =============================================================================
// Fused Dispatch 1: Gate + Up + SwiGLU for ALL active_k experts & T=1..4 tokens
// Grid: (kInterSize / 4, active_k, 1) = (128, active_k, 1)
// Threadgroup: 128 threads = 4 SIMD groups (1 SIMD group per output row)
// Each lane processes 2 Q4_0 blocks (lane and lane + 32) -> 64 blocks = 2048 dim.
// =============================================================================

kernel void moe_q4_fused_gate_up_swiglu(
    device const float4* x_in            [[buffer(0)]], // [T, 2048] as float4 [T, 512]
    device const BlockQ4_0* hot_pool     [[buffer(1)]], // [N_hot, kBlocksPerExpert]
    device const BlockQ4_0* cold_stage   [[buffer(2)]], // [N_cold, kBlocksPerExpert]
    device const ExpertLoc* locs         [[buffer(3)]], // [active_k]
    device float* h_inter_out            [[buffer(4)]], // [T, active_k, 512]
    constant MoEParams& p                [[buffer(5)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + simd_id;
    uint k = tgid.y;
    if (row >= kInterSize || k >= p.active_k) return;

    ExpertLoc loc = locs[k];
    device const BlockQ4_0* exp_base = (loc.is_cold == 0u)
        ? (hot_pool + ulong(loc.slot_index) * ulong(kBlocksPerExpert))
        : (cold_stage + ulong(loc.slot_index) * ulong(kBlocksPerExpert));

    device const BlockQ4_0* gate_row = exp_base + ulong(row) * ulong(kBlocksPerHidden);
    device const BlockQ4_0* up_row   = exp_base + ulong(kGateBlocks) + ulong(row) * ulong(kBlocksPerHidden);

    uint b0 = lane;
    uint b1 = lane + 32u;

    if (p.num_steps == 1u) {
        float g0 = 0.0f, u0 = 0.0f;
        dot_block_q4_t1(gate_row[b0], x_in, b0, g0);
        dot_block_q4_t1(gate_row[b1], x_in, b1, g0);
        dot_block_q4_t1(up_row[b0],   x_in, b0, u0);
        dot_block_q4_t1(up_row[b1],   x_in, b1, u0);
        float gv = simd_sum(g0);
        float uv = simd_sum(u0);
        if (lane == 0u) {
            h_inter_out[k * kInterSize + row] = silu_f32(gv) * uv;
        }
        return;
    }

    if (p.num_steps == 4u) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        dot_block_q4_t4(gate_row[b0], x_in, kHiddenSize / 4u, b0, g0, g1, g2, g3);
        dot_block_q4_t4(gate_row[b1], x_in, kHiddenSize / 4u, b1, g0, g1, g2, g3);
        dot_block_q4_t4(up_row[b0],   x_in, kHiddenSize / 4u, b0, u0, u1, u2, u3);
        dot_block_q4_t4(up_row[b1],   x_in, kHiddenSize / 4u, b1, u0, u1, u2, u3);

        float gv0 = simd_sum(g0), uv0 = simd_sum(u0);
        float gv1 = simd_sum(g1), uv1 = simd_sum(u1);
        float gv2 = simd_sum(g2), uv2 = simd_sum(u2);
        float gv3 = simd_sum(g3), uv3 = simd_sum(u3);
        if (lane == 0u) {
            h_inter_out[(0u * p.active_k + k) * kInterSize + row] = silu_f32(gv0) * uv0;
            h_inter_out[(1u * p.active_k + k) * kInterSize + row] = silu_f32(gv1) * uv1;
            h_inter_out[(2u * p.active_k + k) * kInterSize + row] = silu_f32(gv2) * uv2;
            h_inter_out[(3u * p.active_k + k) * kInterSize + row] = silu_f32(gv3) * uv3;
        }
        return;
    }

    // Generic T = 2 or 3 fallback
    for (uint t = 0u; t < p.num_steps; ++t) {
        device const float4* xt = x_in + ulong(t) * ulong(kHiddenSize / 4u);
        float g0 = 0.0f, u0 = 0.0f;
        dot_block_q4_t1(gate_row[b0], xt, b0, g0);
        dot_block_q4_t1(gate_row[b1], xt, b1, g0);
        dot_block_q4_t1(up_row[b0],   xt, b0, u0);
        dot_block_q4_t1(up_row[b1],   xt, b1, u0);
        float gv = simd_sum(g0);
        float uv = simd_sum(u0);
        if (lane == 0u) {
            h_inter_out[(t * p.active_k + k) * kInterSize + row] = silu_f32(gv) * uv;
        }
    }
}

// =============================================================================
// Fused Dispatch 2: Down Projection + Router-Weighted Reduction across ALL experts
// Grid: (kHiddenSize / 4, 1, 1) = (512, 1, 1)
// Threadgroup: 128 threads = 4 SIMD groups (1 SIMD group per output row)
// K_dim = 512 = 16 Q4_0 blocks:
//   lane 0..15  processes low nibbles  (elements  0..15) of block `lane`
//   lane 16..31 processes high nibbles (elements 16..31) of block `lane - 16`
// -> 100% SIMD lane utilization, zero atomic adds, zero register spills!
// =============================================================================

kernel void moe_q4_fused_down_reduce(
    device const float4* h_inter_in      [[buffer(0)]], // [T, active_k, 512] as float4 [T, active_k, 128]
    device const BlockQ4_0* hot_pool     [[buffer(1)]],
    device const BlockQ4_0* cold_stage   [[buffer(2)]],
    device const ExpertLoc* locs         [[buffer(3)]],
    device float* y_out                  [[buffer(4)]], // [T, 2048]
    constant MoEParams& p                [[buffer(5)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + simd_id;
    if (row >= kHiddenSize) return;

    uint blk_id = lane & 15u;
    uint is_hi  = lane >> 4u; // 0 for lanes 0..15 (low nibbles), 1 for lanes 16..31 (high nibbles)
    uint h_vec_off = blk_id * 8u + is_hi * 4u; // 4 float4s = 16 floats

    if (p.num_steps == 1u) {
        float a0 = 0.0f;
        for (uint k = 0u; k < p.active_k; ++k) {
            ExpertLoc loc = locs[k];
            device const BlockQ4_0* exp_base = (loc.is_cold == 0u)
                ? (hot_pool + ulong(loc.slot_index) * ulong(kBlocksPerExpert))
                : (cold_stage + ulong(loc.slot_index) * ulong(kBlocksPerExpert));

            device const BlockQ4_0& blk = exp_base[ulong(kGateBlocks + kUpBlocks) +
                                                   ulong(row) * ulong(kBlocksPerInter) +
                                                   ulong(blk_id)];
            float wd = float(blk.d) * loc.weight;
            device const float4* h0 = h_inter_in + ulong(k) * ulong(kInterSize / 4u) + h_vec_off;
            float s0 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar b0 = blk.qs[j * 4u + 0u];
                uchar b1 = blk.qs[j * 4u + 1u];
                uchar b2 = blk.qs[j * 4u + 2u];
                uchar b3 = blk.qs[j * 4u + 3u];
                float4 w = (is_hi == 0u)
                    ? float4(float(int(b0 & 0x0Fu) - 8), float(int(b1 & 0x0Fu) - 8),
                             float(int(b2 & 0x0Fu) - 8), float(int(b3 & 0x0Fu) - 8))
                    : float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                             float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
                s0 += dot(w, h0[j]);
            }
            a0 = fma(s0, wd, a0);
        }
        float v0 = simd_sum(a0);
        if (lane == 0u) y_out[row] = v0;
        return;
    }

    if (p.num_steps == 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint stride_t = p.active_k * (kInterSize / 4u);
        for (uint k = 0u; k < p.active_k; ++k) {
            ExpertLoc loc = locs[k];
            device const BlockQ4_0* exp_base = (loc.is_cold == 0u)
                ? (hot_pool + ulong(loc.slot_index) * ulong(kBlocksPerExpert))
                : (cold_stage + ulong(loc.slot_index) * ulong(kBlocksPerExpert));

            device const BlockQ4_0& blk = exp_base[ulong(kGateBlocks + kUpBlocks) +
                                                   ulong(row) * ulong(kBlocksPerInter) +
                                                   ulong(blk_id)];
            float wd = float(blk.d) * loc.weight;
            uint k_off = k * (kInterSize / 4u) + h_vec_off;
            device const float4* h0 = h_inter_in + 0u * stride_t + k_off;
            device const float4* h1 = h_inter_in + 1u * stride_t + k_off;
            device const float4* h2 = h_inter_in + 2u * stride_t + k_off;
            device const float4* h3 = h_inter_in + 3u * stride_t + k_off;

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar b0 = blk.qs[j * 4u + 0u];
                uchar b1 = blk.qs[j * 4u + 1u];
                uchar b2 = blk.qs[j * 4u + 2u];
                uchar b3 = blk.qs[j * 4u + 3u];
                float4 w = (is_hi == 0u)
                    ? float4(float(int(b0 & 0x0Fu) - 8), float(int(b1 & 0x0Fu) - 8),
                             float(int(b2 & 0x0Fu) - 8), float(int(b3 & 0x0Fu) - 8))
                    : float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                             float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
                s0 += dot(w, h0[j]);
                s1 += dot(w, h1[j]);
                s2 += dot(w, h2[j]);
                s3 += dot(w, h3[j]);
            }
            a0 = fma(s0, wd, a0);
            a1 = fma(s1, wd, a1);
            a2 = fma(s2, wd, a2);
            a3 = fma(s3, wd, a3);
        }
        float v0 = simd_sum(a0);
        float v1 = simd_sum(a1);
        float v2 = simd_sum(a2);
        float v3 = simd_sum(a3);
        if (lane == 0u) {
            y_out[0u * kHiddenSize + row] = v0;
            y_out[1u * kHiddenSize + row] = v1;
            y_out[2u * kHiddenSize + row] = v2;
            y_out[3u * kHiddenSize + row] = v3;
        }
        return;
    }

    // Generic T = 2 or 3 fallback
    for (uint t = 0u; t < p.num_steps; ++t) {
        float at = 0.0f;
        for (uint k = 0u; k < p.active_k; ++k) {
            ExpertLoc loc = locs[k];
            device const BlockQ4_0* exp_base = (loc.is_cold == 0u)
                ? (hot_pool + ulong(loc.slot_index) * ulong(kBlocksPerExpert))
                : (cold_stage + ulong(loc.slot_index) * ulong(kBlocksPerExpert));

            device const BlockQ4_0& blk = exp_base[ulong(kGateBlocks + kUpBlocks) +
                                                   ulong(row) * ulong(kBlocksPerInter) +
                                                   ulong(blk_id)];
            float wd = float(blk.d) * loc.weight;
            device const float4* ht = h_inter_in + ulong(t * p.active_k + k) * ulong(kInterSize / 4u) + h_vec_off;
            float st = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uchar b0 = blk.qs[j * 4u + 0u];
                uchar b1 = blk.qs[j * 4u + 1u];
                uchar b2 = blk.qs[j * 4u + 2u];
                uchar b3 = blk.qs[j * 4u + 3u];
                float4 w = (is_hi == 0u)
                    ? float4(float(int(b0 & 0x0Fu) - 8), float(int(b1 & 0x0Fu) - 8),
                             float(int(b2 & 0x0Fu) - 8), float(int(b3 & 0x0Fu) - 8))
                    : float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                             float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
                st += dot(w, ht[j]);
            }
            at = fma(st, wd, at);
        }
        float vt = simd_sum(at);
        if (lane == 0u) y_out[t * kHiddenSize + row] = vt;
    }
}

// =============================================================================
// Unfused Baseline Kernels (1 GEMV dispatch per projection per expert per token)
// =============================================================================

kernel void moe_q4_unfused_gemv(
    device const float4* x_in            [[buffer(0)]],
    device const BlockQ4_0* hot_pool     [[buffer(1)]],
    device const BlockQ4_0* cold_stage   [[buffer(2)]],
    device const ExpertLoc* locs         [[buffer(3)]],
    device float* y_out                  [[buffer(4)]],
    constant MoEParams& p                [[buffer(5)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + simd_id;
    if (row >= p.out_dim) return;

    ExpertLoc loc = locs[p.expert_idx];
    device const BlockQ4_0* exp_base = (loc.is_cold == 0u)
        ? (hot_pool + ulong(loc.slot_index) * ulong(kBlocksPerExpert))
        : (cold_stage + ulong(loc.slot_index) * ulong(kBlocksPerExpert));

    device const BlockQ4_0* w_row = exp_base + ulong(p.part_offset) + ulong(row) * ulong(p.in_blocks);

    float acc = 0.0f;
    for (uint b = lane; b < p.in_blocks; b += 32u) {
        device const BlockQ4_0& blk = w_row[b];
        float d = float(blk.d);
        device const float4* xb = x_in + ulong(p.step_idx) * ulong(p.in_blocks * 8u) + b * 8u;
        float s = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uchar b0 = blk.qs[j * 4u + 0u];
            uchar b1 = blk.qs[j * 4u + 1u];
            uchar b2 = blk.qs[j * 4u + 2u];
            uchar b3 = blk.qs[j * 4u + 3u];
            float4 w_lo = float4(float(int(b0 & 0x0Fu) - 8), float(int(b1 & 0x0Fu) - 8),
                                 float(int(b2 & 0x0Fu) - 8), float(int(b3 & 0x0Fu) - 8));
            float4 w_hi = float4(float(int(b0 >> 4) - 8), float(int(b1 >> 4) - 8),
                                 float(int(b2 >> 4) - 8), float(int(b3 >> 4) - 8));
            s += dot(w_lo, xb[j]) + dot(w_hi, xb[4u + j]);
        }
        acc = fma(s, d, acc);
    }

    float val = simd_sum(acc);
    if (lane == 0u) {
        y_out[row] = val;
    }
}

kernel void moe_unfused_swiglu(
    device const float* gate_in          [[buffer(0)]],
    device const float* up_in            [[buffer(1)]],
    device float* h_out                  [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= kInterSize) return;
    h_out[tid] = silu_f32(gate_in[tid]) * up_in[tid];
}

kernel void moe_unfused_weighted_add(
    device const float* expert_y         [[buffer(0)]],
    device float* y_accum                [[buffer(1)]],
    constant MoEParams& p                [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= kHiddenSize) return;
    uint out_idx = p.step_idx * kHiddenSize + tid;
    if (p.expert_idx == 0u) {
        y_accum[out_idx] = expert_y[tid] * p.scale_w;
    } else {
        y_accum[out_idx] += expert_y[tid] * p.scale_w;
    }
}
