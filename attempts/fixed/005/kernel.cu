#include <torch/extension.h>

__global__ void vdp_rk4_kernel(float* mu, float* x, float* v, int64_t steps, float dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t N = x->numel();

    if (idx >= N) return;

    float x1, v1, x2, v2, x3, v3, x4, v4;
    for (int64_t s = 0; s < steps; ++s) {
        x1 = v[idx];
        v1 = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5f * dt * x1;
        v2 = v[idx] + 0.5f * dt * v1;
        x3 = x[idx] + 0.5f * dt * x2;
        v3 = v[idx] + 0.5f * dt * v2;
        x4 = x[idx] + dt * x3;
        v4 = v[idx] + dt * v3;
        x[idx] += dt / 6.0f * (x1 + 2 * x2 + 2 * x3 + x4);
        v[idx] += dt / 6.0f * (v1 + 2 * v2 + 2 * v3 + v4);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = x.numel();
    float fdt = static_cast<float>(dt);

    vdp_rk4_kernel<<<(N + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, fdt);
    cudaDeviceSynchronize();
}
