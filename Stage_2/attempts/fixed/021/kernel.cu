#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* __restrict__ mu, float* __restrict__ x, float* __restrict__ v, int64_t steps, float dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n = x->numel();

    if (idx >= n) return;

    for (int64_t step = 0; step < steps; ++step) {
        float k1x = v[idx];
        float k1v = mu[idx] * (1.0f - x[idx] * x[idx]) * v[idx] - x[idx];
        float x2 = x[idx] + 0.5f * dt * k1x;
        float v2 = v[idx] + 0.5f * dt * k1v;
        float k2x = v2;
        float k2v = mu[idx] * (1.0f - x2 * x2) * v2 - x2;
        float x3 = x[idx] + 0.5f * dt * k2x;
        float v3 = v[idx] + 0.5f * dt * k2v;
        float k3x = v3;
        float k3v = mu[idx] * (1.0f - x3 * x3) * v3 - x3;
        float x4 = x[idx] + dt * k3x;
        float v4 = v[idx] + dt * k3v;
        float k4x = v4;
        float k4v = mu[idx] * (1.0f - x4 * x4) * v4 - x4;
        x[idx] += dt / 6.0f * (k1x + 2.0f * k2x + 2.0f * k3x + k4x);
        v[idx] += dt / 6.0f * (k1v + 2.0f * k2v + 2.0f * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t n = x.numel();
    float dt_float = static_cast<float>(dt);

    vdp_rk4_kernel<<<(n + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt_float);
}
