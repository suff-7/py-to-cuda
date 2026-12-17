#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* __restrict__ mu, float* __restrict__ x, float* __restrict__ v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float dx, dv, x2, v2, x3, v3, x4, v4;
    float k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;

    if (idx < x->size(0)) {
        dx = v[idx];
        dv = mu[idx] * (1.0f - x[idx] * x[idx]) * v[idx] - x[idx];

        x2 = x[idx] + 0.5f * dt * dx;
        v2 = v[idx] + 0.5f * dt * dv;
        k2x = v2;
        k2v = mu[idx] * (1.0f - x2 * x2) * v2 - x2;

        x3 = x[idx] + 0.5f * dt * k2x;
        v3 = v[idx] + 0.5f * dt * k2v;
        k3x = v3;
        k3v = mu[idx] * (1.0f - x3 * x3) * v3 - x3;

        x4 = x[idx] + dt * k3x;
        v4 = v[idx] + dt * k3v;
        k4x = v4;
        k4v = mu[idx] * (1.0f - x4 * x4) * v4 - x4;

        x[idx] = x[idx] + dt / 6.0f * (dx + 2.0f * k2x + 2.0f * k3x + k4x);
        v[idx] = v[idx] + dt / 6.0f * (dv + 2.0f * k2v + 2.0f * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int threads_per_block = 256;
    int blocks_per_grid = (x.size(0) + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
    cudaDeviceSynchronize();
}
