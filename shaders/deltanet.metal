#include <metal_stdlib>
using namespace metal;

struct DeltaNetParams {
    uint num_k_heads;
    uint num_v_heads;
    uint num_steps;
    uint step_idx; // Used by unfused single-step kernels
};

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// =============================================================================
// Unfused Baseline Kernels (4 dispatches per token t, matching naive framework)
// State layout S: [num_v_heads, DV=128, DK=128] viewed as float4 [H, 128, 32]
// =============================================================================

kernel void deltanet_unfused_norm_qk(
    device const float4* q_in      [[buffer(0)]],
    device const float4* k_in      [[buffer(1)]],
    device float4* q_out           [[buffer(2)]],
    device float4* k_out           [[buffer(3)]],
    constant DeltaNetParams& p     [[buffer(4)]],
    uint kh                        [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    if (kh >= p.num_k_heads) return;
    uint base = (p.step_idx * p.num_k_heads + kh) * 32u + lane;
    float4 qv = q_in[base];
    float4 kv = k_in[base];

    float q_norm_sq = simd_sum(dot(qv, qv));
    float k_norm_sq = simd_sum(dot(kv, kv));

    float q_scale = rsqrt(q_norm_sq + 1e-6f) * rsqrt(128.0f);
    float k_scale = rsqrt(k_norm_sq + 1e-6f);

    q_out[kh * 32u + lane] = qv * q_scale;
    k_out[kh * 32u + lane] = kv * k_scale;
}

kernel void deltanet_unfused_decay_retrieve(
    device float4* state           [[buffer(0)]],
    device const float4* k_norm    [[buffer(1)]],
    device const float* g_in       [[buffer(2)]],
    device float* v_hat_out        [[buffer(3)]],
    constant DeltaNetParams& p     [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tgid.y;
    uint v_col = tgid.x * 4u + simd_id;
    if (h >= p.num_v_heads || v_col >= 128u) return;

    uint gqa_ratio = p.num_v_heads / p.num_k_heads;
    uint kh = h / gqa_ratio;

    float alpha = exp(g_in[p.step_idx * p.num_v_heads + h]);
    uint s_idx = (h * 128u + v_col) * 32u + lane;
    float4 sv = state[s_idx] * alpha;
    state[s_idx] = sv;

    float4 kv = k_norm[kh * 32u + lane];
    float v_hat = simd_sum(dot(sv, kv));
    if (lane == 0u) {
        v_hat_out[h * 128u + v_col] = v_hat;
    }
}

kernel void deltanet_unfused_update_state(
    device float4* state           [[buffer(0)]],
    device const float4* k_norm    [[buffer(1)]],
    device const float* v_in       [[buffer(2)]],
    device const float* v_hat_in   [[buffer(3)]],
    device const float* beta_in    [[buffer(4)]],
    constant DeltaNetParams& p     [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tgid.y;
    uint v_col = tgid.x * 4u + simd_id;
    if (h >= p.num_v_heads || v_col >= 128u) return;

    uint gqa_ratio = p.num_v_heads / p.num_k_heads;
    uint kh = h / gqa_ratio;

    float beta_val = beta_in[p.step_idx * p.num_v_heads + h];
    float v_val = v_in[(p.step_idx * p.num_v_heads + h) * 128u + v_col];
    float v_hat = v_hat_in[h * 128u + v_col];
    float delta = beta_val * (v_val - v_hat);

    uint s_idx = (h * 128u + v_col) * 32u + lane;
    float4 kv = k_norm[kh * 32u + lane];
    state[s_idx] = fma(kv, float4(delta), state[s_idx]);
}

kernel void deltanet_unfused_query_gate(
    device const float4* state     [[buffer(0)]],
    device const float4* q_norm    [[buffer(1)]],
    device const float* z_in       [[buffer(2)]],
    device float* y_out            [[buffer(3)]],
    constant DeltaNetParams& p     [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tgid.y;
    uint v_col = tgid.x * 4u + simd_id;
    if (h >= p.num_v_heads || v_col >= 128u) return;

    uint gqa_ratio = p.num_v_heads / p.num_k_heads;
    uint kh = h / gqa_ratio;

    uint s_idx = (h * 128u + v_col) * 32u + lane;
    float4 sv = state[s_idx];
    float4 qv = q_norm[kh * 32u + lane];
    float o_val = simd_sum(dot(sv, qv));

    if (lane == 0u) {
        uint out_idx = (p.step_idx * p.num_v_heads + h) * 128u + v_col;
        float z_val = z_in[out_idx];
        y_out[out_idx] = o_val * silu_f32(z_val);
    }
}

// =============================================================================
// Fused Register-Resident Multi-Token (MTP) Gated DeltaNet Kernel
//
// Each threadgroup has 4 SIMD groups (128 threads).
// Each SIMD group (32 lanes) owns V_TILE = 4 contiguous v-columns across all
// DK = 128 rows (each lane holds 4 floats = float4 per v-column -> 16 floats).
//
// State S is loaded ONCE from unified memory, updated across ALL T tokens
// purely in registers with simd_sum (ZERO threadgroup barriers!), and stored
// ONCE back to unified memory.
// =============================================================================

kernel void deltanet_fused_mtp(
    device float4* state           [[buffer(0)]],
    device const float4* q_in      [[buffer(1)]],
    device const float4* k_in      [[buffer(2)]],
    device const float* v_in       [[buffer(3)]],
    device const float* z_in       [[buffer(4)]],
    device const float* g_in       [[buffer(5)]],
    device const float* beta_in    [[buffer(6)]],
    device float* y_out            [[buffer(7)]],
    constant DeltaNetParams& p     [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tgid.y;
    uint v_base = tgid.x * 16u + simd_id * 4u;
    if (h >= p.num_v_heads || v_base >= 128u) return;

    uint gqa_ratio = p.num_v_heads / p.num_k_heads;
    uint kh = h / gqa_ratio;

    // Load 4 columns x 4 k-elements = 16 floats of state ONCE into registers
    uint row_base = h * 128u + v_base;
    float4 s0 = state[(row_base + 0u) * 32u + lane];
    float4 s1 = state[(row_base + 1u) * 32u + lane];
    float4 s2 = state[(row_base + 2u) * 32u + lane];
    float4 s3 = state[(row_base + 3u) * 32u + lane];

    const float inv_sqrt_dk = rsqrt(128.0f);

    for (uint t = 0u; t < p.num_steps; ++t) {
        uint qk_idx = (t * p.num_k_heads + kh) * 32u + lane;
        float4 qv = q_in[qk_idx];
        float4 kv = k_in[qk_idx];

        // L2-normalize q and k in-register via single-instruction simd_sum
        float q_inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * inv_sqrt_dk;
        float k_inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        qv *= q_inv;
        kv *= k_inv;

        uint hb_idx = t * p.num_v_heads + h;
        float alpha = exp(g_in[hb_idx]);
        float beta_val = beta_in[hb_idx];

        uint v_off = hb_idx * 128u + v_base;
        float v0 = v_in[v_off + 0u];
        float v1 = v_in[v_off + 1u];
        float v2 = v_in[v_off + 2u];
        float v3 = v_in[v_off + 3u];

        // 1. Decay state in registers
        s0 *= alpha;
        s1 *= alpha;
        s2 *= alpha;
        s3 *= alpha;

        // 2. Retrieve v_hat = S^T k (4 columns via simd_sum)
        float vh0 = simd_sum(dot(s0, kv));
        float vh1 = simd_sum(dot(s1, kv));
        float vh2 = simd_sum(dot(s2, kv));
        float vh3 = simd_sum(dot(s3, kv));

        // 3. Delta-rule rank-1 update in registers
        float d0 = beta_val * (v0 - vh0);
        float d1 = beta_val * (v1 - vh1);
        float d2 = beta_val * (v2 - vh2);
        float d3 = beta_val * (v3 - vh3);

        s0 = fma(kv, float4(d0), s0);
        s1 = fma(kv, float4(d1), s1);
        s2 = fma(kv, float4(d2), s2);
        s3 = fma(kv, float4(d3), s3);

        // 4. Query output o = S^T q
        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        // 5. Output SiLU gate and store (coalesced single-lane write per 4 floats)
        if (lane == 0u) {
            y_out[v_off + 0u] = o0 * silu_f32(z_in[v_off + 0u]);
            y_out[v_off + 1u] = o1 * silu_f32(z_in[v_off + 1u]);
            y_out[v_off + 2u] = o2 * silu_f32(z_in[v_off + 2u]);
            y_out[v_off + 3u] = o3 * silu_f32(z_in[v_off + 3u]);
        }
    }

    // Store updated state ONCE back to unified memory
    state[(row_base + 0u) * 32u + lane] = s0;
    state[(row_base + 1u) * 32u + lane] = s1;
    state[(row_base + 2u) * 32u + lane] = s2;
    state[(row_base + 3u) * 32u + lane] = s3;
}

// =============================================================================
// Memory-First FP16-State / FP32-Compute Fused Multi-Token Gated DeltaNet
//
// Cuts DeltaNet recurrent state RAM & bandwidth by 50% (60 MiB -> 30 MiB on
// Qwen4-35B-A3B) while keeping full FP32 accumulation inside GPU registers!
// =============================================================================

kernel void deltanet_fused_mtp_f16state(
    device half4* state            [[buffer(0)]],
    device const float4* q_in      [[buffer(1)]],
    device const float4* k_in      [[buffer(2)]],
    device const float* v_in       [[buffer(3)]],
    device const float* z_in       [[buffer(4)]],
    device const float* g_in       [[buffer(5)]],
    device const float* beta_in    [[buffer(6)]],
    device float* y_out            [[buffer(7)]],
    constant DeltaNetParams& p     [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tgid.y;
    uint v_base = tgid.x * 16u + simd_id * 4u;
    if (h >= p.num_v_heads || v_base >= 128u) return;

    uint gqa_ratio = p.num_v_heads / p.num_k_heads;
    uint kh = h / gqa_ratio;

    uint row_base = h * 128u + v_base;
    float4 s0 = float4(state[(row_base + 0u) * 32u + lane]);
    float4 s1 = float4(state[(row_base + 1u) * 32u + lane]);
    float4 s2 = float4(state[(row_base + 2u) * 32u + lane]);
    float4 s3 = float4(state[(row_base + 3u) * 32u + lane]);

    const float inv_sqrt_dk = rsqrt(128.0f);

    for (uint t = 0u; t < p.num_steps; ++t) {
        uint qk_idx = (t * p.num_k_heads + kh) * 32u + lane;
        float4 qv = q_in[qk_idx];
        float4 kv = k_in[qk_idx];

        float q_inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * inv_sqrt_dk;
        float k_inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        qv *= q_inv;
        kv *= k_inv;

        uint hb_idx = t * p.num_v_heads + h;
        float alpha = exp(g_in[hb_idx]);
        float beta_val = beta_in[hb_idx];

        uint v_off = hb_idx * 128u + v_base;
        float v0 = v_in[v_off + 0u];
        float v1 = v_in[v_off + 1u];
        float v2 = v_in[v_off + 2u];
        float v3 = v_in[v_off + 3u];

        s0 *= alpha;
        s1 *= alpha;
        s2 *= alpha;
        s3 *= alpha;

        float vh0 = simd_sum(dot(s0, kv));
        float vh1 = simd_sum(dot(s1, kv));
        float vh2 = simd_sum(dot(s2, kv));
        float vh3 = simd_sum(dot(s3, kv));

        float d0 = beta_val * (v0 - vh0);
        float d1 = beta_val * (v1 - vh1);
        float d2 = beta_val * (v2 - vh2);
        float d3 = beta_val * (v3 - vh3);

        s0 = fma(kv, float4(d0), s0);
        s1 = fma(kv, float4(d1), s1);
        s2 = fma(kv, float4(d2), s2);
        s3 = fma(kv, float4(d3), s3);

        float o0 = simd_sum(dot(s0, qv));
        float o1 = simd_sum(dot(s1, qv));
        float o2 = simd_sum(dot(s2, qv));
        float o3 = simd_sum(dot(s3, qv));

        if (lane == 0u) {
            y_out[v_off + 0u] = o0 * silu_f32(z_in[v_off + 0u]);
            y_out[v_off + 1u] = o1 * silu_f32(z_in[v_off + 1u]);
            y_out[v_off + 2u] = o2 * silu_f32(z_in[v_off + 2u]);
            y_out[v_off + 3u] = o3 * silu_f32(z_in[v_off + 3u]);
        }
    }

    state[(row_base + 0u) * 32u + lane] = half4(s0);
    state[(row_base + 1u) * 32u + lane] = half4(s1);
    state[(row_base + 2u) * 32u + lane] = half4(s2);
    state[(row_base + 3u) * 32u + lane] = half4(s3);
}
