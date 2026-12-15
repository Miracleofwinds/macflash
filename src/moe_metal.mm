#include "macflash/moe_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace macflash {

struct MoEParamsCPU {
    uint32_t active_k;
    uint32_t num_steps;
    uint32_t expert_idx;
    uint32_t step_idx;
    uint32_t out_dim;
    uint32_t in_blocks;
    uint32_t part_offset;
    float    scale_w;
};

static uint16_t fp32_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float fp16_to_fp32(uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

void quantize_matrix_q4_0(const float* src, size_t n_elems, BlockQ4_0* dst) {
    const size_t n_blocks = n_elems / 32;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        float max_v = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float av = std::fabs(x[i]);
            if (av > amax) {
                amax = av;
                max_v = x[i];
            }
        }
        float d = max_v / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = fp32_to_fp16(d);

        for (int i = 0; i < 16; ++i) {
            float x0 = x[i] * id;
            float x1 = x[i + 16] * id;
            int q0 = std::min(15, std::max(0, static_cast<int>(std::floor(x0 + 8.5f))));
            int q1 = std::min(15, std::max(0, static_cast<int>(std::floor(x1 + 8.5f))));
            dst[b].qs[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

static double dot_q4_row_fp64(const BlockQ4_0* row_blocks, uint32_t n_blocks, const float* x) {
    double sum = 0.0;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        double d = static_cast<double>(fp16_to_fp32(row_blocks[b].d));
        double bs = 0.0;
        const float* xb = x + b * 32;
        for (int i = 0; i < 16; ++i) {
            uint8_t q = row_blocks[b].qs[i];
            double w0 = static_cast<double>(static_cast<int>(q & 0x0F) - 8);
            double w1 = static_cast<double>(static_cast<int>(q >> 4) - 8);
            bs += w0 * static_cast<double>(xb[i]) + w1 * static_cast<double>(xb[i + 16]);
        }
        sum += bs * d;
    }
    return sum;
}

void moe_q4_cpu_fp64_ref(uint32_t active_k,
                         uint32_t num_steps,
                         const std::vector<float>& x,
                         const BlockQ4_0* hot_pool,
                         const BlockQ4_0* cold_stage,
                         const ExpertLoc* locs,
                         std::vector<float>& y_out) {
    y_out.assign(static_cast<size_t>(num_steps) * kQwen4HiddenSize, 0.0f);
    std::vector<double> acc_y(static_cast<size_t>(num_steps) * kQwen4HiddenSize, 0.0);
    std::vector<float> h_inter(kQwen4InterSize);

    constexpr uint32_t kBlocksHidden = kQwen4HiddenSize / 32;
    constexpr uint32_t kBlocksInter = kQwen4InterSize / 32;

    for (uint32_t t = 0; t < num_steps; ++t) {
        const float* xt = x.data() + static_cast<size_t>(t) * kQwen4HiddenSize;
        for (uint32_t k = 0; k < active_k; ++k) {
            const ExpertLoc& loc = locs[k];
            const BlockQ4_0* exp_base = (loc.is_cold == 0)
                ? (hot_pool + static_cast<size_t>(loc.slot_index) * kQwen4BlocksPerExpert)
                : (cold_stage + static_cast<size_t>(loc.slot_index) * kQwen4BlocksPerExpert);
            const BlockQ4_0* gate_w = exp_base;
            const BlockQ4_0* up_w   = exp_base + kQwen4GateBlocks;
            const BlockQ4_0* down_w = exp_base + kQwen4GateBlocks + kQwen4UpBlocks;

            for (uint32_t r = 0; r < kQwen4InterSize; ++r) {
                double g = dot_q4_row_fp64(gate_w + r * kBlocksHidden, kBlocksHidden, xt);
                double u = dot_q4_row_fp64(up_w + r * kBlocksHidden, kBlocksHidden, xt);
                double silu_g = g / (1.0 + std::exp(-g));
                h_inter[r] = static_cast<float>(silu_g * u);
            }

            double w_router = static_cast<double>(loc.weight);
            for (uint32_t r = 0; r < kQwen4HiddenSize; ++r) {
                double d_val = dot_q4_row_fp64(down_w + r * kBlocksInter, kBlocksInter, h_inter.data());
                acc_y[static_cast<size_t>(t) * kQwen4HiddenSize + r] += w_router * d_val;
            }
        }
    }

    for (size_t i = 0; i < y_out.size(); ++i) {
        y_out[i] = static_cast<float>(acc_y[i]);
    }
}

struct MoEQ4MetalRunner::Impl {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_fused_gate_up = nil;
    id<MTLComputePipelineState> pso_fused_down = nil;
    id<MTLComputePipelineState> pso_unfused_gemv = nil;
    id<MTLComputePipelineState> pso_unfused_swiglu = nil;
    id<MTLComputePipelineState> pso_unfused_add = nil;

    id<MTLBuffer> scratch_h_inter = nil; // [max_steps, max_active_k, 512]
    id<MTLBuffer> scratch_gate = nil;    // [512] (unfused)
    id<MTLBuffer> scratch_up = nil;      // [512] (unfused)
    id<MTLBuffer> scratch_h1 = nil;      // [512] (unfused)
    id<MTLBuffer> scratch_y1 = nil;      // [2048] (unfused)
};

MoEQ4MetalRunner::MoEQ4MetalRunner() : impl_(std::make_unique<Impl>()) {}
MoEQ4MetalRunner::~MoEQ4MetalRunner() = default;

bool MoEQ4MetalRunner::init(void* mtl_device,
                            const std::string& shader_path,
                            uint32_t max_active_k,
                            uint32_t max_steps) {
    if (mtl_device == nullptr) return false;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
        NSError* err = nil;
        NSString* path = [NSString stringWithUTF8String:shader_path.c_str()];
        NSString* src = [NSString stringWithContentsOfFile:path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::fprintf(stderr, "MoEQ4MetalRunner: failed to read %s: %s\n",
                         shader_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "MoEQ4MetalRunner: shader compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                std::fprintf(stderr, "MoEQ4MetalRunner: function %s not found\n", name);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::fprintf(stderr, "MoEQ4MetalRunner: PSO %s failed: %s\n",
                             name, perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        impl_->device = dev;
        impl_->library = lib;
        impl_->pso_fused_gate_up = make_pso("moe_q4_fused_gate_up_swiglu");
        impl_->pso_fused_down = make_pso("moe_q4_fused_down_reduce");
        impl_->pso_unfused_gemv = make_pso("moe_q4_unfused_gemv");
        impl_->pso_unfused_swiglu = make_pso("moe_unfused_swiglu");
        impl_->pso_unfused_add = make_pso("moe_unfused_weighted_add");

        if (!impl_->pso_fused_gate_up || !impl_->pso_fused_down ||
            !impl_->pso_unfused_gemv || !impl_->pso_unfused_swiglu || !impl_->pso_unfused_add) {
            return false;
        }

        size_t h_bytes = static_cast<size_t>(max_steps) * max_active_k * kQwen4InterSize * sizeof(float);
        impl_->scratch_h_inter = [dev newBufferWithLength:h_bytes options:MTLResourceStorageModePrivate];
        impl_->scratch_gate = [dev newBufferWithLength:kQwen4InterSize * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->scratch_up = [dev newBufferWithLength:kQwen4InterSize * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->scratch_h1 = [dev newBufferWithLength:kQwen4InterSize * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->scratch_y1 = [dev newBufferWithLength:kQwen4HiddenSize * sizeof(float) options:MTLResourceStorageModePrivate];
        return true;
    }
}

void MoEQ4MetalRunner::encode_fused(void* mtl_cmd_buf,
                                    void* x_buf,
                                    void* hot_pool_buf,
                                    void* cold_stage_buf,
                                    void* locs_buf,
                                    size_t locs_offset_bytes,
                                    void* y_buf,
                                    uint32_t active_k,
                                    uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> hot = (__bridge id<MTLBuffer>)hot_pool_buf;
        id<MTLBuffer> cold = (__bridge id<MTLBuffer>)cold_stage_buf;
        id<MTLBuffer> locs = (__bridge id<MTLBuffer>)locs_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

        MoEParamsCPU p{};
        p.active_k = active_k;
        p.num_steps = num_steps;

        // Dispatch 1: Gate + Up + SwiGLU across all active_k experts & T=1..4 tokens
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_fused_gate_up];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:hot offset:0 atIndex:1];
            [enc setBuffer:cold offset:0 atIndex:2];
            [enc setBuffer:locs offset:locs_offset_bytes atIndex:3];
            [enc setBuffer:impl_->scratch_h_inter offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kQwen4InterSize / 4, active_k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }

        // Dispatch 2: Down Projection + Router-Weighted Reduction across all active_k experts
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_fused_down];
            [enc setBuffer:impl_->scratch_h_inter offset:0 atIndex:0];
            [enc setBuffer:hot offset:0 atIndex:1];
            [enc setBuffer:cold offset:0 atIndex:2];
            [enc setBuffer:locs offset:locs_offset_bytes atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kQwen4HiddenSize / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
    }
}

void MoEQ4MetalRunner::encode_unfused(void* mtl_cmd_buf,
                                      void* x_buf,
                                      void* hot_pool_buf,
                                      void* cold_stage_buf,
                                      const ExpertLoc* locs_host,
                                      void* locs_buf,
                                      size_t locs_offset_bytes,
                                      void* y_buf,
                                      uint32_t active_k,
                                      uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> hot = (__bridge id<MTLBuffer>)hot_pool_buf;
        id<MTLBuffer> cold = (__bridge id<MTLBuffer>)cold_stage_buf;
        id<MTLBuffer> locs = (__bridge id<MTLBuffer>)locs_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;

        for (uint32_t t = 0; t < num_steps; ++t) {
            for (uint32_t k = 0; k < active_k; ++k) {
                MoEParamsCPU p{};
                p.active_k = active_k;
                p.num_steps = num_steps;
                p.expert_idx = k;
                p.step_idx = t;
                p.scale_w = locs_host[k].weight;

                // 1. Gate GEMV
                p.out_dim = kQwen4InterSize;
                p.in_blocks = kQwen4HiddenSize / 32;
                p.part_offset = 0;
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:impl_->pso_unfused_gemv];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:hot offset:0 atIndex:1];
                    [enc setBuffer:cold offset:0 atIndex:2];
                    [enc setBuffer:locs offset:locs_offset_bytes atIndex:3];
                    [enc setBuffer:impl_->scratch_gate offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kQwen4InterSize / 4, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                }

                // 2. Up GEMV
                p.part_offset = kQwen4GateBlocks;
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:impl_->pso_unfused_gemv];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:hot offset:0 atIndex:1];
                    [enc setBuffer:cold offset:0 atIndex:2];
                    [enc setBuffer:locs offset:locs_offset_bytes atIndex:3];
                    [enc setBuffer:impl_->scratch_up offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kQwen4InterSize / 4, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                }

                // 3. SwiGLU
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:impl_->pso_unfused_swiglu];
                    [enc setBuffer:impl_->scratch_gate offset:0 atIndex:0];
                    [enc setBuffer:impl_->scratch_up offset:0 atIndex:1];
                    [enc setBuffer:impl_->scratch_h1 offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(kQwen4InterSize / 128, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                }

                // 4. Down GEMV (reads scratch_h1 at step_idx=0)
                p.step_idx = 0;
                p.out_dim = kQwen4HiddenSize;
                p.in_blocks = kQwen4InterSize / 32;
                p.part_offset = kQwen4GateBlocks + kQwen4UpBlocks;
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:impl_->pso_unfused_gemv];
                    [enc setBuffer:impl_->scratch_h1 offset:0 atIndex:0];
                    [enc setBuffer:hot offset:0 atIndex:1];
                    [enc setBuffer:cold offset:0 atIndex:2];
                    [enc setBuffer:locs offset:locs_offset_bytes atIndex:3];
                    [enc setBuffer:impl_->scratch_y1 offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kQwen4HiddenSize / 4, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                }

                // 5. Router-weighted accumulate into y_buf[t]
                p.step_idx = t;
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:impl_->pso_unfused_add];
                    [enc setBuffer:impl_->scratch_y1 offset:0 atIndex:0];
                    [enc setBuffer:y offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(kQwen4HiddenSize / 128, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                }
            }
        }
    }
}

} // namespace macflash
