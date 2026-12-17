#include <torch/extension.h>
#include <cstddef>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, double dt) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    for (int64_t s = 0; s < steps; ++s) {
        float k1x = v[i];
        float k1v = mu[i] * (1 - x[i] * x[i]) * v[i] - x[i];
        float x2 = x[i] + 0.5 * dt * k1x;
        float v2 = v[i] + 0.5 * dt * k1v;
        float k2x = v2;
        float k2v = mu[i] * (1 - x2 * x2) * v2 - x2;
        float x3 = x[i] + 0.5 * dt * k2x;
        float v3 = v[i] + 0.5 * dt * k2v;
        float k3x = v3;
        float k3v = mu[i] * (1 - x3 * x3) * v3 - x3;
        float x4 = x[i] + dt * k3x;
        float v4 = v[i] + dt * k3v;
        float k4x = v4;
        float k4v = mu[i] * (1 - x4 * x4) * v4 - x4;
        x[i] += dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v[i] += dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = mu.numel();
    const float* mu_data = mu.data_ptr<float>();
    float* x_data = x.data_ptr<float>();
    float* v_data = v.data_ptr<float>();

    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_data, x_data, v_data, N, steps, dt);
}
