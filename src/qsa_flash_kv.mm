#include "macflash/qsa_flash_kv.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace macflash {

static uint16_t kv_fp32_to_fp16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float kv_fp16_to_fp32(uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

struct QSAFlashParamsCPU {
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t num_blocks;
    uint32_t num_steps;
};

void quantize_kv_block_q8(const float* k_fp32, const float* v_fp32, KVBlockQ8& out_block) {
    auto quant_vec = [](const float* src, int8_t* dst_q, float* dst_scale) {
        for (uint32_t g = 0; g < kQSAGroupsPerVec; ++g) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < kQSAGroupSize; ++i) {
                amax = std::max(amax, std::fabs(src[g * kQSAGroupSize + i]));
            }
            float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_scale = 1.0f / scale;
            dst_scale[g] = scale;
            for (uint32_t i = 0; i < kQSAGroupSize; ++i) {
                int qv = static_cast<int>(std::lrintf(src[g * kQSAGroupSize + i] * inv_scale));
                qv = std::max(-127, std::min(127, qv));
                dst_q[g * kQSAGroupSize + i] = static_cast<int8_t>(qv);
            }
        }
    };

    for (uint32_t tok = 0; tok < kQSABlockTokens; ++tok) {
        quant_vec(k_fp32 + tok * kQSAHeadDim,
                  out_block.k_q + tok * kQSAHeadDim,
                  out_block.k_scale + tok * kQSAGroupsPerVec);
        quant_vec(v_fp32 + tok * kQSAHeadDim,
                  out_block.v_q + tok * kQSAHeadDim,
                  out_block.v_scale + tok * kQSAGroupsPerVec);
    }
}

void quantize_kv_block_q4(const float* k_fp32, const float* v_fp32, KVBlockQ4& out_block) {
    auto quant_vec = [](const float* src, uint8_t* dst_q, uint16_t* dst_scale) {
        for (uint32_t g = 0; g < kQSAGroupsPerVec; ++g) {
            const float* xg = src + g * kQSAGroupSize;
            float amax = 0.0f;
            float max_v = 0.0f;
            for (uint32_t i = 0; i < kQSAGroupSize; ++i) {
                float av = std::fabs(xg[i]);
                if (av > amax) {
                    amax = av;
                    max_v = xg[i];
                }
            }
            float d = max_v / -8.0f;
            float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            dst_scale[g] = kv_fp32_to_fp16(d);
            for (uint32_t i = 0; i < 16; ++i) {
                int q0 = std::min(15, std::max(0, static_cast<int>(std::floor(xg[i] * id + 8.5f))));
                int q1 = std::min(15, std::max(0, static_cast<int>(std::floor(xg[i + 16] * id + 8.5f))));
                dst_q[g * 16 + i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    };

    for (uint32_t tok = 0; tok < kQSABlockTokens; ++tok) {
        quant_vec(k_fp32 + tok * kQSAHeadDim,
                  out_block.k_q + tok * (kQSAHeadDim / 2),
                  out_block.k_scale + tok * kQSAGroupsPerVec);
        quant_vec(v_fp32 + tok * kQSAHeadDim,
                  out_block.v_q + tok * (kQSAHeadDim / 2),
                  out_block.v_scale + tok * kQSAGroupsPerVec);
    }
}

void qsa_flash_kv_q4_cpu_ref(const QSAFlashConfig& cfg,
                             uint32_t num_steps,
                             uint32_t num_blocks,
                             const std::vector<float>& q,
                             const KVBlockQ4* blocks,
                             std::vector<float>& out) {
    const uint32_t Hq = cfg.num_q_heads;
    const uint32_t Hkv = cfg.num_kv_heads;
    const uint32_t gqa_ratio = Hq / Hkv;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kQSAHeadDim));

    out.assign(static_cast<size_t>(num_steps) * Hq * kQSAHeadDim, 0.0f);

    for (uint32_t t = 0; t < num_steps; ++t) {
        for (uint32_t qh = 0; qh < Hq; ++qh) {
            uint32_t kvh = qh / gqa_ratio;
            const float* q_ptr = q.data() + (static_cast<size_t>(t) * Hq + qh) * kQSAHeadDim;

            double m_i = -1e300;
            double l_i = 0.0;
            double acc[kQSAHeadDim];
            for (uint32_t d = 0; d < kQSAHeadDim; ++d) acc[d] = 0.0;

            for (uint32_t b = 0; b < num_blocks; ++b) {
                const KVBlockQ4& blk = blocks[b * Hkv + kvh];
                for (uint32_t tok = 0; tok < kQSABlockTokens; ++tok) {
                    double dot_qk = 0.0;
                    for (uint32_t g = 0; g < kQSAGroupsPerVec; ++g) {
                        double ks = static_cast<double>(kv_fp16_to_fp32(blk.k_scale[tok * kQSAGroupsPerVec + g]));
                        const uint8_t* kp = blk.k_q + tok * (kQSAHeadDim / 2) + g * 16;
                        for (uint32_t i = 0; i < 16; ++i) {
                            uint32_t d0 = g * kQSAGroupSize + i;
                            uint32_t d1 = d0 + 16;
                            double kv0 = static_cast<double>(static_cast<int>(kp[i] & 0x0F) - 8) * ks;
                            double kv1 = static_cast<double>(static_cast<int>(kp[i] >> 4) - 8) * ks;
                            dot_qk += static_cast<double>(q_ptr[d0]) * kv0 + static_cast<double>(q_ptr[d1]) * kv1;
                        }
                    }
                    double score = dot_qk * inv_sqrt_d;
                    double m_new = std::max(m_i, score);
                    double exp_old = (l_i == 0.0) ? 0.0 : std::exp(m_i - m_new);
                    double exp_cur = std::exp(score - m_new);
                    l_i = l_i * exp_old + exp_cur;
                    m_i = m_new;

                    for (uint32_t g = 0; g < kQSAGroupsPerVec; ++g) {
                        double vs = static_cast<double>(kv_fp16_to_fp32(blk.v_scale[tok * kQSAGroupsPerVec + g]));
                        const uint8_t* vp = blk.v_q + tok * (kQSAHeadDim / 2) + g * 16;
                        for (uint32_t i = 0; i < 16; ++i) {
                            uint32_t d0 = g * kQSAGroupSize + i;
                            uint32_t d1 = d0 + 16;
                            double vv0 = static_cast<double>(static_cast<int>(vp[i] & 0x0F) - 8) * vs;
                            double vv1 = static_cast<double>(static_cast<int>(vp[i] >> 4) - 8) * vs;
                            acc[d0] = acc[d0] * exp_old + exp_cur * vv0;
                            acc[d1] = acc[d1] * exp_old + exp_cur * vv1;
                        }
                    }
                }
            }

            float* o_ptr = out.data() + (static_cast<size_t>(t) * Hq + qh) * kQSAHeadDim;
            double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
            for (uint32_t d = 0; d < kQSAHeadDim; ++d) {
                o_ptr[d] = static_cast<float>(acc[d] * inv_l);
            }
        }
    }
}

void qsa_flash_kv_cpu_ref(const QSAFlashConfig& cfg,
                          uint32_t num_steps,
                          uint32_t num_blocks,
                          const std::vector<float>& q,
                          const KVBlockQ8* blocks,
                          std::vector<float>& out) {
    const uint32_t Hq = cfg.num_q_heads;
    const uint32_t Hkv = cfg.num_kv_heads;
    const uint32_t gqa_ratio = Hq / Hkv;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kQSAHeadDim));

    out.assign(static_cast<size_t>(num_steps) * Hq * kQSAHeadDim, 0.0f);

    for (uint32_t t = 0; t < num_steps; ++t) {
        for (uint32_t qh = 0; qh < Hq; ++qh) {
            uint32_t kvh = qh / gqa_ratio;
            const float* q_ptr = q.data() + (static_cast<size_t>(t) * Hq + qh) * kQSAHeadDim;

            double m_i = -1e300;
            double l_i = 0.0;
            double acc[kQSAHeadDim];
            for (uint32_t d = 0; d < kQSAHeadDim; ++d) acc[d] = 0.0;

            for (uint32_t b = 0; b < num_blocks; ++b) {
                const KVBlockQ8& blk = blocks[b * Hkv + kvh];
                for (uint32_t tok = 0; tok < kQSABlockTokens; ++tok) {
                    double dot_qk = 0.0;
                    for (uint32_t g = 0; g < kQSAGroupsPerVec; ++g) {
                        double ks = static_cast<double>(blk.k_scale[tok * kQSAGroupsPerVec + g]);
                        for (uint32_t i = 0; i < kQSAGroupSize; ++i) {
                            uint32_t d = g * kQSAGroupSize + i;
                            double kv = static_cast<double>(blk.k_q[tok * kQSAHeadDim + d]) * ks;
                            dot_qk += static_cast<double>(q_ptr[d]) * kv;
                        }
                    }
                    double score = dot_qk * inv_sqrt_d;
                    double m_new = std::max(m_i, score);
                    double exp_old = (l_i == 0.0) ? 0.0 : std::exp(m_i - m_new);
                    double exp_cur = std::exp(score - m_new);
                    l_i = l_i * exp_old + exp_cur;
                    m_i = m_new;

                    for (uint32_t g = 0; g < kQSAGroupsPerVec; ++g) {
                        double vs = static_cast<double>(blk.v_scale[tok * kQSAGroupsPerVec + g]);
                        for (uint32_t i = 0; i < kQSAGroupSize; ++i) {
                            uint32_t d = g * kQSAGroupSize + i;
                            double vv = static_cast<double>(blk.v_q[tok * kQSAHeadDim + d]) * vs;
                            acc[d] = acc[d] * exp_old + exp_cur * vv;
                        }
                    }
                }
            }

            float* o_ptr = out.data() + (static_cast<size_t>(t) * Hq + qh) * kQSAHeadDim;
            double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
            for (uint32_t d = 0; d < kQSAHeadDim; ++d) {
                o_ptr[d] = static_cast<float>(acc[d] * inv_l);
            }
        }
    }
}

struct QSAFlashKVRunner::Impl {
    id<MTLDevice> device = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_decode = nil;
    id<MTLComputePipelineState> pso_decode_q4 = nil;
};

QSAFlashKVRunner::QSAFlashKVRunner() : impl_(std::make_unique<Impl>()) {}
QSAFlashKVRunner::~QSAFlashKVRunner() = default;

bool QSAFlashKVRunner::init(void* mtl_device,
                            const std::string& shader_path,
                            const QSAFlashConfig& cfg) {
    if (mtl_device == nullptr) return false;
    if ((cfg.num_q_heads % cfg.num_kv_heads) != 0) {
        std::fprintf(stderr, "QSAFlashKVRunner: num_q_heads must be divisible by num_kv_heads\n");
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
            std::fprintf(stderr, "QSAFlashKVRunner: failed to read shader %s: %s\n",
                         shader_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "QSAFlashKVRunner: shader compile failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:@"qsa_flash_kv_q8_decode"];
        id<MTLFunction> fn_q4 = [lib newFunctionWithName:@"qsa_flash_kv_q4_decode"];
        if (!fn || !fn_q4) {
            std::fprintf(stderr, "QSAFlashKVRunner: required Q8/Q4 decode kernels not found\n");
            return false;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        id<MTLComputePipelineState> pso_q4 = [dev newComputePipelineStateWithFunction:fn_q4 error:&err];
        if (!pso || !pso_q4) {
            std::fprintf(stderr, "QSAFlashKVRunner: PSO failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        impl_->device = dev;
        impl_->library = lib;
        impl_->pso_decode = pso;
        impl_->pso_decode_q4 = pso_q4;
        return true;
    }
}

void QSAFlashKVRunner::encode_decode(void* mtl_cmd_buf,
                                     void* q_buf,
                                     void* kv_blocks_buf,
                                     size_t kv_blocks_offset,
                                     void* out_buf,
                                     uint32_t num_blocks,
                                     uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> kv = (__bridge id<MTLBuffer>)kv_blocks_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

        QSAFlashParamsCPU p{cfg_.num_q_heads, cfg_.num_kv_heads, num_blocks, num_steps};

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_decode];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:kv offset:kv_blocks_offset atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_q_heads, num_steps, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
}

void QSAFlashKVRunner::encode_decode_q4(void* mtl_cmd_buf,
                                        void* q_buf,
                                        void* kv_blocks_q4_buf,
                                        size_t kv_blocks_offset,
                                        void* out_buf,
                                        uint32_t num_blocks,
                                        uint32_t num_steps) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> kv = (__bridge id<MTLBuffer>)kv_blocks_q4_buf;
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)out_buf;

        QSAFlashParamsCPU p{cfg_.num_q_heads, cfg_.num_kv_heads, num_blocks, num_steps};

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_decode_q4];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:kv offset:kv_blocks_offset atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cfg_.num_q_heads, num_steps, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
}

} // namespace macflash
