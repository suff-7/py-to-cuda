#include <torch/extension.h>

__global__ void vdp_rk4_kernel(float* mu, float* x, float* v, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n = x[0] == 0 ? 1 : x[0]; // Assuming x[0] contains the number of oscillators

    if (idx < n) {
        float x1, v1, x2, v2, x3, v3, x4, v4;
        for (int64_t s = 0; s < steps; ++s) {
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
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t n = x.size(0);
    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
}
