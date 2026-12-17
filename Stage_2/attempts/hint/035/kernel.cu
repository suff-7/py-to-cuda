#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* __restrict__ mu, float* __restrict__ x, float* __restrict__ v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float mu_val = mu[idx];
    float x_val = x[idx];
    float v_val = v[idx];

    for (int64_t step = 0; step < steps; ++step) {
        float k1x = v_val;
        float k1v = mu_val * (1 - x_val * x_val) * v_val - x_val;
        float x2 = x_val + 0.5f * dt * k1x;
        float v2 = v_val + 0.5f * dt * k1v;
        float k2x = v2;
        float k2v = mu_val * (1 - x2 * x2) * v2 - x2;
        float x3 = x_val + 0.5f * dt * k2x;
        float v3 = v_val + 0.5f * dt * k2v;
        float k3x = v3;
        float k3v = mu_val * (1 - x3 * x3) * v3 - x3;
        float x4 = x_val + dt * k3x;
        float v4 = v_val + dt * k3v;
        float k4x = v4;
        float k4v = mu_val * (1 - x4 * x4) * v4 - x4;

        x_val = x_val + dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_val = v_val + dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[idx] = x_val;
    v[idx] = v_val;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = x.numel();
    const int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(err)));
    }
}
