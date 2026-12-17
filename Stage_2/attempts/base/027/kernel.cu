#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;
    float x2, v2, x3, v3, x4, v4;

    for (int64_t s = 0; s < steps; ++s) {
        k1x = v[idx];
        k1v = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5 * dt * k1x;
        v2 = v[idx] + 0.5 * dt * k1v;
        k2x = v2;
        k2v = mu[idx] * (1 - x2 * x2) * v2 - x2;
        x3 = x[idx] + 0.5 * dt * k2x;
        v3 = v[idx] + 0.5 * dt * k2v;
        k3x = v3;
        k3v = mu[idx] * (1 - x3 * x3) * v3 - x3;
        x4 = x[idx] + dt * k3x;
        v4 = v[idx] + dt * k3v;
        k4x = v4;
        k4v = mu[idx] * (1 - x4 * x4) * v4 - x4;
        x[idx] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v[idx] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = x.numel();
    const float* mu_data = mu.data_ptr<float>();
    float* x_data = x.data_ptr<float>();
    float* v_data = v.data_ptr<float>();

    int threads_per_block = 256;
    int blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_data, x_data, v_data, N, steps, dt);
    cudaDeviceSynchronize();
}
