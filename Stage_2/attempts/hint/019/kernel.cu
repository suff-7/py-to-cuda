#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float mui = mu[idx];
    float xi = x[idx];
    float vi = v[idx];

    for (int64_t step = 0; step < steps; ++step) {
        float k1x = vi;
        float k1v = mui * (1 - xi * xi) * vi - xi;
        float x2 = xi + 0.5f * dt * k1x;
        float v2 = vi + 0.5f * dt * k1v;
        float k2x = v2;
        float k2v = mui * (1 - x2 * x2) * v2 - x2;
        float x3 = xi + 0.5f * dt * k2x;
        float v3 = vi + 0.5f * dt * k2v;
        float k3x = v3;
        float k3v = mui * (1 - x3 * x3) * v3 - x3;
        float x4 = xi + dt * k3x;
        float v4 = vi + dt * k3v;
        float k4x = v4;
        float k4v = mui * (1 - x4 * x4) * v4 - x4;
        xi = xi + dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        vi = vi + dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[idx] = xi;
    v[idx] = vi;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = mu.size(0);
    const float* mu_ptr = mu.data_ptr<float>();
    float* x_ptr = x.data_ptr<float>();
    float* v_ptr = v.data_ptr<float>();

    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_ptr, x_ptr, v_ptr, N, steps, dt);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(err)));
    }
}
