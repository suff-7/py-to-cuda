#include <torch/extension.h>

__global__ void vdp_rk4_kernel(torch::PackedTensorAccessor32<float, 1> mu_acc,
                                torch::PackedTensorAccessor32<float, 1> x_acc,
                                torch::PackedTensorAccessor32<float, 1> v_acc,
                                int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x_acc.size(0)) return;

    for (int64_t s = 0; s < steps; ++s) {
        float k1x = v_acc[idx];
        float k1v = mu_acc[idx] * (1 - x_acc[idx] * x_acc[idx]) * v_acc[idx] - x_acc[idx];
        float x2 = x_acc[idx] + 0.5f * dt * k1x;
        float v2 = v_acc[idx] + 0.5f * dt * k1v;
        float k2x = v2;
        float k2v = mu_acc[idx] * (1 - x2 * x2) * v2 - x2;
        float x3 = x_acc[idx] + 0.5f * dt * k2x;
        float v3 = v_acc[idx] + 0.5f * dt * k2v;
        float k3x = v3;
        float k3v = mu_acc[idx] * (1 - x3 * x3) * v3 - x3;
        float x4 = x_acc[idx] + dt * k3x;
        float v4 = v_acc[idx] + dt * k3v;
        float k4x = v4;
        float k4v = mu_acc[idx] * (1 - x4 * x4) * v4 - x4;
        x_acc[idx] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_acc[idx] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    auto mu_acc = mu.accessor<float, 1>();
    auto x_acc = x.accessor<float, 1>();
    auto v_acc = v.accessor<float, 1>();

    int threads_per_block = 256;
    int blocks_per_grid = (x.numel() + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_acc, x_acc, v_acc, steps, dt);
}
