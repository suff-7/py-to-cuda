#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(float* mu, float* x, float* v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x->numel()) return;

    float x0, v0, k1x, k1v, x2, v2, k2x, k2v, x3, v3, k3x, k3v, x4, v4, k4x, k4v;

    for (int64_t step = 0; step < steps; ++step) {
        x0 = x[idx];
        v0 = v[idx];
        k1x = v0;
        k1v = mu[idx] * (1 - x0 * x0) * v0 - x0;
        x2 = x0 + 0.5 * dt * k1x;
        v2 = v0 + 0.5 * dt * k1v;
        k2x = v2;
        k2v = mu[idx] * (1 - x2 * x2) * v2 - x2;
        x3 = x0 + 0.5 * dt * k2x;
        v3 = v0 + 0.5 * dt * k2v;
        k3x = v3;
        k3v = mu[idx] * (1 - x3 * x3) * v3 - x3;
        x4 = x0 + dt * k3x;
        v4 = v0 + dt * k3v;
        k4x = v4;
        k4v = mu[idx] * (1 - x4 * x4) * v4 - x4;
        x[idx] = x0 + dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v[idx] = v0 + dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    vdp_rk4_kernel<<<(x.numel() + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
    cudaDeviceSynchronize();
}
