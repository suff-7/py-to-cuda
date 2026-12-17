#include <torch/extension.h>
#include <cublas_v2.h>

__global__ void vdp_rk4_kernel(float* mu, float* x, float* v, int64_t steps, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int step = 0; step < steps; ++step) {
        float k1x = v[idx];
        float k1v = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        float x2 = x[idx] + 0.5f * dt * k1x;
        float v2 = v[idx] + 0.5f * dt * k1v;
        float k2x = v2;
        float k2v = mu[idx] * (1 - x2 * x2) * v2 - x2;
        float x3 = x[idx] + 0.5f * dt * k2x;
        float v3 = v[idx] + 0.5f * dt * k2v;
        float k3x = v3;
        float k3v = mu[idx] * (1 - x3 * x3) * v3 - x3;
        float x4 = x[idx] + dt * k3x;
        float v4 = v[idx] + dt * k3v;
        float k4x = v4;
        float k4v = mu[idx] * (1 - x4 * x4) * v4 - x4;

        x[idx] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v[idx] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);

        idx += stride;
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = x.numel();
    int threads_per_block = 256;
    int blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, static_cast<float>(dt));
}
