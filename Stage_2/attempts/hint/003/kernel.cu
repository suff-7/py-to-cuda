#include <torch/extension.h>

__global__ void vdp_rk4_kernel(torch::PackedTensorAccessor<float, 1> mu, torch::PackedTensorAccessor<float, 1> x, torch::PackedTensorAccessor<float, 1> v, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x.size(0)) return;

    float x_reg = x[idx];
    float v_reg = v[idx];
    float mu_reg = mu[idx];

    for (int64_t i = 0; i < steps; ++i) {
        float k1x = v_reg;
        float k1v = mu_reg * (1 - x_reg * x_reg) * v_reg - x_reg;
        float x2 = x_reg + 0.5 * dt * k1x;
        float v2 = v_reg + 0.5 * dt * k1v;
        float k2x = v2;
        float k2v = mu_reg * (1 - x2 * x2) * v2 - x2;
        float x3 = x_reg + 0.5 * dt * k2x;
        float v3 = v_reg + 0.5 * dt * k2v;
        float k3x = v3;
        float k3v = mu_reg * (1 - x3 * x3) * v3 - x3;
        float x4 = x_reg + dt * k3x;
        float v4 = v_reg + dt * k3v;
        float k4x = v4;
        float k4v = mu_reg * (1 - x4 * x4) * v4 - x4;
        x_reg = x_reg + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_reg = v_reg + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[idx] = x_reg;
    v[idx] = v_reg;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    vdp_rk4_kernel<<<(x.numel() + 255) / 256, 256>>>(mu.packed_accessor<float, 1>(), x.packed_accessor<float, 1>(), v.packed_accessor<float, 1>(), steps, dt);
}
