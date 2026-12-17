#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x->numel()) return;

    float x1, x2, x3, x4, v1, v2, v3, v4;
    x1 = x[idx];
    v1 = v[idx];

    for (int64_t i = 0; i < steps; ++i) {
        v2 = v1 + 0.5f * dt * (mu[idx] * (1.0f - x1 * x1) * v1 - x1);
        x2 = x1 + 0.5f * dt * v1;
        v3 = v2 + 0.5f * dt * (mu[idx] * (1.0f - x2 * x2) * v2 - x2);
        x3 = x2 + 0.5f * dt * v2;
        v4 = v3 + dt * (mu[idx] * (1.0f - x3 * x3) * v3 - x3);
        x4 = x3 + dt * v3;

        x1 = x[idx] + dt / 6.0f * (v1 + 2.0f * v2 + 2.0f * v3 + v4);
        v1 = v[idx] + dt / 6.0f * (v1 + 2.0f * v2 + 2.0f * v3 + v4);
    }

    x[idx] = x1;
    v[idx] = v1;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    vdp_rk4_kernel<<<(x.numel() + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
}
