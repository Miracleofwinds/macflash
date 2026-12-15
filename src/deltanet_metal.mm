#include "macflash/deltanet_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>

namespace macflash {

struct DeltaNetParamsCPU {
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t num_steps;
    uint32_t step_idx;
};

void deltanet_cpu_fp64_ref(const DeltaNetConfig& cfg,
                           uint32_t num_steps,
                           std::vector<float>& state_io,
                           const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v,
                           const std::vector<float>& z,
                           const std::vector<float>& g,
                           const std::vector<float>& beta,
                           std::vector<float>& y_out) {
    const uint32_t Hk = cfg.num_k_heads;
    const uint32_t Hv = cfg.num_v_heads;
    const uint32_t DK = cfg.dk;
    const uint32_t DV = cfg.dv;
    const uint32_t gqa_ratio = Hv / Hk;

    std::vector<double> S(state_io.size());
    for (size_t i = 0; i < state_io.size(); ++i) {
        S[i] = static_cast<double>(state_io[i]);
    }
    y_out.assign(static_cast<size_t>(num_steps) * Hv * DV, 0.0f);

    const double inv_sqrt_dk = 1.0 / std::sqrt(static_cast<double>(DK));

    for (uint32_t t = 0; t < num_steps; ++t) {
        // Pre-normalize q and k per k-head
        std::vector<double> qn(Hk * DK, 0.0);
        std::vector<double> kn(Hk * DK, 0.0);
        for (uint32_t kh = 0; kh < Hk; ++kh) {
            double q_sq = 0.0, k_sq = 0.0;
            size_t base = (static_cast<size_t>(t) * Hk + kh) * DK;
            for (uint32_t i = 0; i < DK; ++i) {
                double qv = static_cast<double>(q[base + i]);
                double kv = static_cast<double>(k[base + i]);
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            double q_scale = inv_sqrt_dk / std::sqrt(q_sq + 1e-6);
            double k_scale = 1.0 / std::sqrt(k_sq + 1e-6);
            for (uint32_t i = 0; i < DK; ++i) {
                qn[kh * DK + i] = static_cast<double>(q[base + i]) * q_scale;
                kn[kh * DK + i] = static_cast<double>(k[base + i]) * k_scale;
            }
        }

        for (uint32_t h = 0; h < Hv; ++h) {
            uint32_t kh = h / gqa_ratio;
            double alpha = std::exp(static_cast<double>(g[t * Hv + h]));
            double beta_val = static_cast<double>(beta[t * Hv + h]);
            size_t v_base = (static_cast<size_t>(t) * Hv + h) * DV;

            for (uint32_t j = 0; j < DV; ++j) {
                size_t s_row = (static_cast<size_t>(h) * DV + j) * DK;
                double v_hat = 0.0;
                for (uint32_t i = 0; i < DK; ++i) {
                    S[s_row + i] *= alpha;
                    v_hat += S[s_row + i] * kn[kh * DK + i];
                }
                double delta = beta_val * (static_cast<double>(v[v_base + j]) - v_hat);
                double o_val = 0.0;
                for (uint32_t i = 0; i < DK; ++i) {
                    S[s_row + i] += kn[kh * DK + i] * delta;
                    o_val += S[s_row + i] * qn[kh * DK + i];
                }
                double zv = static_cast<double>(z[v_base + j]);
                double silu_z = zv / (1.0 + std::exp(-zv));
                y_out[v_base + j] = static_cast<float>(o_val * silu_z);
            }
        }
    }

    for (size_t i = 0; i < state_io.size(); ++i) {
        state_io[i] = static_cast<float>(S[i]);
    }
}

struct DeltaNetMetalRunner::Impl {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_norm_qk = nil;
    id<MTLComputePipelineState> pso_decay_retrieve = nil;
    id<MTLComputePipelineState> pso_update_state = nil;
    id<MTLComputePipelineState> pso_query_gate = nil;
    id<MTLComputePipelineState> pso_fused_mtp = nil;
    id<MTLComputePipelineState> pso_fused_mtp_f16 = nil;

    // Scratch buffers for unfused path
    id<MTLBuffer> scratch_q_norm = nil;
    id<MTLBuffer> scratch_k_norm = nil;
    id<MTLBuffer> scratch_v_hat = nil;
};

DeltaNetMetalRunner::DeltaNetMetalRunner() : impl_(std::make_unique<Impl>()) {}
DeltaNetMetalRunner::~DeltaNetMetalRunner() = default;

bool DeltaNetMetalRunner::init(void* mtl_device,
                               const std::string& shader_path,
                               const DeltaNetConfig& cfg) {
    if (mtl_device == nullptr) return false;
    if (cfg.dk != 128 || cfg.dv != 128 || (cfg.num_v_heads % cfg.num_k_heads) != 0) {
        std::fprintf(stderr, "DeltaNetMetalRunner: requires dk=128, dv=128, Hv %% Hk == 0\n");
        return false;
    }
    cfg_ = cfg;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
        NSError* err = nil;
        NSString* path = [NSString stringWithUTF8String:shader_path.c_str()];
        NSString* src = [NSString stringWithContentsOfFile:path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "DeltaNetMetalRunner: failed to read shader %s: %s\n",
                         shader_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "DeltaNetMetalRunner: shader compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::fprintf(stderr, "DeltaNetMetalRunner: function %s not found\n", name);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::fprintf(stderr, "DeltaNetMetalRunner: PSO %s failed: %s\n",
                             name, perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        impl_->device = dev;
        impl_->library = lib;
        impl_->pso_norm_qk = make_pso("deltanet_unfused_norm_qk");
        impl_->pso_decay_retrieve = make_pso("deltanet_unfused_decay_retrieve");
        impl_->pso_update_state = make_pso("deltanet_unfused_update_state");
        impl_->pso_query_gate = make_pso("deltanet_unfused_query_gate");
        impl_->pso_fused_mtp = make_pso("deltanet_fused_mtp");
        impl_->pso_fused_mtp_f16 = make_pso("deltanet_fused_mtp_f16state");

        if (!impl_->pso_norm_qk || !impl_->pso_decay_retrieve ||
            !impl_->pso_update_state || !impl_->pso_query_gate ||
            !impl_->pso_fused_mtp || !impl_->pso_fused_mtp_f16) {
            return false;
        }

        size_t qk_bytes = static_cast<size_t>(cfg.num_k_heads) * cfg.dk * sizeof(float);
        size_t vh_bytes = static_cast<size_t>(cfg.num_v_heads) * cfg.dv * sizeof(float);
        impl_->scratch_q_norm = [dev newBufferWithLength:qk_bytes options:MTLResourceStorageModePrivate];
        impl_->scratch_k_norm = [dev newBufferWithLength:qk_bytes options:MTLResourceStorageModePrivate];
        impl_->scratch_v_hat = [dev newBufferWithLength:vh_bytes options:MTLResourceStorageModePrivate];
        return true;
    }
}

void DeltaNetMetalRunner::encode_unfused(void* mtl_cmd_buf,
                                         void* state_buf,
                                         void* q_buf,
                                         void* k_buf,
                                         void* v_buf,
                                         void* z_buf,
                                         void* g_buf,
                                         void* beta_buf,
                                         void* y_buf,
                                         uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)state_buf;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_buf;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> z = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> g = (__bridge id<MTLBuffer>)g_buf;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)beta_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

        for (uint32_t t = 0; t < num_steps; ++t) {
            DeltaNetParamsCPU p{cfg_.num_k_heads, cfg_.num_v_heads, num_steps, t};

            // Pass 1: norm q & k
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_norm_qk];
                [enc setBuffer:q offset:0 atIndex:0];
                [enc setBuffer:k offset:0 atIndex:1];
                [enc setBuffer:impl_->scratch_q_norm offset:0 atIndex:2];
                [enc setBuffer:impl_->scratch_k_norm offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_k_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
            }

            // Pass 2: decay state & retrieve v_hat
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_decay_retrieve];
                [enc setBuffer:s offset:0 atIndex:0];
                [enc setBuffer:impl_->scratch_k_norm offset:0 atIndex:1];
                [enc setBuffer:g offset:0 atIndex:2];
                [enc setBuffer:impl_->scratch_v_hat offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(128 / 4, cfg_.num_v_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }

            // Pass 3: update state
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_update_state];
                [enc setBuffer:s offset:0 atIndex:0];
                [enc setBuffer:impl_->scratch_k_norm offset:0 atIndex:1];
                [enc setBuffer:v offset:0 atIndex:2];
                [enc setBuffer:impl_->scratch_v_hat offset:0 atIndex:3];
                [enc setBuffer:b offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(128 / 4, cfg_.num_v_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }

            // Pass 4: query & output gate
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_query_gate];
                [enc setBuffer:s offset:0 atIndex:0];
                [enc setBuffer:impl_->scratch_q_norm offset:0 atIndex:1];
                [enc setBuffer:z offset:0 atIndex:2];
                [enc setBuffer:y offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(128 / 4, cfg_.num_v_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
            }
        }
    }
}

void DeltaNetMetalRunner::encode_fused(void* mtl_cmd_buf,
                                       void* state_buf,
                                       void* q_buf,
                                       void* k_buf,
                                       void* v_buf,
                                       void* z_buf,
                                       void* g_buf,
                                       void* beta_buf,
                                       void* y_buf,
                                       uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)state_buf;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_buf;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> z = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> g = (__bridge id<MTLBuffer>)g_buf;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)beta_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

        DeltaNetParamsCPU p{cfg_.num_k_heads, cfg_.num_v_heads, num_steps, 0};

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_fused_mtp];
        [enc setBuffer:s offset:0 atIndex:0];
        [enc setBuffer:q offset:0 atIndex:1];
        [enc setBuffer:k offset:0 atIndex:2];
        [enc setBuffer:v offset:0 atIndex:3];
        [enc setBuffer:z offset:0 atIndex:4];
        [enc setBuffer:g offset:0 atIndex:5];
        [enc setBuffer:b offset:0 atIndex:6];
        [enc setBuffer:y offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        // 4 SIMD groups = 128 threads = 16 v-columns per threadgroup -> 128/16 = 8 TGs per head
        [enc dispatchThreadgroups:MTLSizeMake(128 / 16, cfg_.num_v_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
}

void DeltaNetMetalRunner::encode_fused_f16state(void* mtl_cmd_buf,
                                                void* state_f16_buf,
                                                void* q_buf,
                                                void* k_buf,
                                                void* v_buf,
                                                void* z_buf,
                                                void* g_buf,
                                                void* beta_buf,
                                                void* y_buf,
                                                uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> s = (__bridge id<MTLBuffer>)state_f16_buf;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> k = (__bridge id<MTLBuffer>)k_buf;
        id<MTLBuffer> v = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> z = (__bridge id<MTLBuffer>)z_buf;
        id<MTLBuffer> g = (__bridge id<MTLBuffer>)g_buf;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)beta_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

        DeltaNetParamsCPU p{cfg_.num_k_heads, cfg_.num_v_heads, num_steps, 0};

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_fused_mtp_f16];
        [enc setBuffer:s offset:0 atIndex:0];
        [enc setBuffer:q offset:0 atIndex:1];
        [enc setBuffer:k offset:0 atIndex:2];
        [enc setBuffer:v offset:0 atIndex:3];
        [enc setBuffer:z offset:0 atIndex:4];
        [enc setBuffer:g offset:0 atIndex:5];
        [enc setBuffer:b offset:0 atIndex:6];
        [enc setBuffer:y offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(128 / 16, cfg_.num_v_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
}

} // namespace macflash
