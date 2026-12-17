#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t n, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int64_t s = 0; s < steps; ++s) {
        float k1x = v[idx];
        float k1v = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];

        float x2 = x[idx] + 0.5 * dt * k1x;
        float v2 = v[idx] + 0.5 * dt * k1v;
        float k2x = v2;
        float k2v = mu[idx] * (1 - x2 * x2) * v2 - x2;

        float x3 = x[idx] + 0.5 * dt * k2x;
        float v3 = v[idx] + 0.5 * dt * k2v;
        float k3x = v3;
        float k3v = mu[idx] * (1 - x3 * x3) * v3 - x3;

        float x4 = x[idx] + dt * k3x;
        float v4 = v[idx] + dt * k3v;
        float k4x = v4;
        float k4v = mu[idx] * (1 - x4 * x4) * v4 - x4;

        x[idx] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v[idx] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t n = x.numel();
    const float* mu_data = mu.data_ptr<float>();
    float* x_data = x.data_ptr<float>();
    float* v_data = v.data_ptr<float>();

    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_data, x_data, v_data, n, steps, dt);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }
}
