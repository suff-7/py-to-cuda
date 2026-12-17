#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, float dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float dx, dv;
    for (int64_t step = 0; step < steps; ++step) {
        dx = v[idx];
        dv = mu[idx] * (1.0f - x[idx] * x[idx]) * v[idx] - x[idx];
        float x2 = x[idx] + 0.5f * dt * dx;
        float v2 = v[idx] + 0.5f * dt * dv;
        dx = v2;
        dv = mu[idx] * (1.0f - x2 * x2) * v2 - x2;
        float x3 = x[idx] + 0.5f * dt * dx;
        v2 = v[idx] + 0.5f * dt * dv;
        dx = v2;
        dv = mu[idx] * (1.0f - x3 * x3) * v2 - x3;
        x2 = x[idx] + dt * dx;
        v2 = v[idx] + dt * dv;
        dx = v2;
        dv = mu[idx] * (1.0f - x2 * x2) * v2 - x2;
        x[idx] += dt / 6.0f * (dx + 2.0f * x2 + 2.0f * x3 + dx);
        v[idx] += dt / 6.0f * (dv + 2.0f * v2 + 2.0f * v2 + dv);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = x.numel();
    float dt_float = static_cast<float>(dt);
    vdp_rk4_kernel<<<(N + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), N, steps, dt_float);
    torch::cuda::synchronize();
}
