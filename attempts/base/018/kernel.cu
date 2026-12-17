#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x1, x2, x3, x4, v1, v2, v3, v4;
    for (int step = 0; step < steps; ++step) {
        x1 = v[idx];
        v1 = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5 * dt * x1;
        v2 = v[idx] + 0.5 * dt * v1;
        x3 = x[idx] + 0.5 * dt * x2;
        v3 = v[idx] + 0.5 * dt * v2;
        x4 = x[idx] + dt * x3;
        v4 = v[idx] + dt * v3;
        x[idx] += dt / 6.0 * (x1 + 2 * x2 + 2 * x3 + x4);
        v[idx] += dt / 6.0 * (v1 + 2 * v2 + 2 * v3 + v4);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    const float* mu_ptr = mu.data_ptr<float>();
    float* x_ptr = x.data_ptr<float>();
    float* v_ptr = v.data_ptr<float>();
    int64_t n = x.numel();
    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;
    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_ptr, x_ptr, v_ptr, steps, dt);
}
