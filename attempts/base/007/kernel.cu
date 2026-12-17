#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x->numel()) return;

    float x1, v1, x2, v2, x3, v3, x4, v4;
    for (int64_t step = 0; step < steps; ++step) {
        x1 = x[idx];
        v1 = v[idx];
        x2 = x1 + 0.5 * dt * v1;
        v2 = v1 + 0.5 * dt * (mu[idx] * (1 - x1 * x1) * v1 - x1);
        x3 = x1 + 0.5 * dt * v2;
        v3 = v1 + 0.5 * dt * (mu[idx] * (1 - x2 * x2) * v2 - x2);
        x4 = x1 + dt * v3;
        v4 = v1 + dt * (mu[idx] * (1 - x3 * x3) * v3 - x3);
        x[idx] += dt / 6.0 * (x1 + 2 * x2 + 2 * x3 + x4);
        v[idx] += dt / 6.0 * (v1 + 2 * v2 + 2 * v3 + v4);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    const int64_t n = x.numel();
    const int64_t threads_per_block = 256;
    const int64_t blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }
}
