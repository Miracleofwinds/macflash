#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace macflash {

struct DeltaNetConfig {
    uint32_t num_k_heads = 16;
    uint32_t num_v_heads = 48;
    uint32_t dk = 128;
    uint32_t dv = 128;
};

// CPU FP64 reference implementation for strict numerical validation.
// Layout of state_io: [num_v_heads, dv=128, dk=128]
// Layout of q, k: [num_steps, num_k_heads, dk=128]
// Layout of v, z, y_out: [num_steps, num_v_heads, dv=128]
// Layout of g, beta: [num_steps, num_v_heads]
void deltanet_cpu_fp64_ref(const DeltaNetConfig& cfg,
                           uint32_t num_steps,
                           std::vector<float>& state_io,
                           const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v,
                           const std::vector<float>& z,
                           const std::vector<float>& g,
                           const std::vector<float>& beta,
                           std::vector<float>& y_out);

class DeltaNetMetalRunner {
public:
    DeltaNetMetalRunner();
    ~DeltaNetMetalRunner();
    DeltaNetMetalRunner(const DeltaNetMetalRunner&) = delete;
    DeltaNetMetalRunner& operator=(const DeltaNetMetalRunner&) = delete;

    // mtl_device is (__bridge void*)id<MTLDevice>
    bool init(void* mtl_device, const std::string& shader_path, const DeltaNetConfig& cfg);

    // Encode unfused (4 dispatches/step) onto an existing MTLCommandBuffer.
    void encode_unfused(void* mtl_cmd_buf,
                        void* state_buf,
                        void* q_buf,
                        void* k_buf,
                        void* v_buf,
                        void* z_buf,
                        void* g_buf,
                        void* beta_buf,
                        void* y_buf,
                        uint32_t num_steps);

    // Encode fused single-pass register-resident MTP kernel (FP32 state) onto an existing MTLCommandBuffer.
    void encode_fused(void* mtl_cmd_buf,
                      void* state_buf,
                      void* q_buf,
                      void* k_buf,
                      void* v_buf,
                      void* z_buf,
                      void* g_buf,
                      void* beta_buf,
                      void* y_buf,
                      uint32_t num_steps);

    // Encode fused single-pass register-resident MTP kernel with FP16 stored state (-50% RAM & BW).
    void encode_fused_f16state(void* mtl_cmd_buf,
                               void* state_f16_buf,
                               void* q_buf,
                               void* k_buf,
                               void* v_buf,
                               void* z_buf,
                               void* g_buf,
                               void* beta_buf,
                               void* y_buf,
                               uint32_t num_steps);

    const DeltaNetConfig& config() const { return cfg_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    DeltaNetConfig cfg_{};
};

} // namespace macflash
