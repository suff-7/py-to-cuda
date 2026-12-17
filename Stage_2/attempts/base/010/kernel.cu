#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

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
    int64_t N = x.size(0);
    const float* mu_ptr = mu.data_ptr<float>();
    float* x_ptr = x.data_ptr<float>();
    float* v_ptr = v.data_ptr<float>();

    dim3 blocks((N + 255) / 256, 1, 1);
    dim3 threads(256, 1, 1);

    vdp_rk4_kernel<<<blocks, threads>>>(mu_ptr, x_ptr, v_ptr, N, steps, dt);

    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(error)));
    }
}
