#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t n, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float dx, dv, x2, v2, x3, v3, x4, v4;
    for (int64_t s = 0; s < steps; ++s) {
        dx = v[idx];
        dv = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5 * dt * dx;
        v2 = v[idx] + 0.5 * dt * dv;
        dx = v2;
        dv = mu[idx] * (1 - x2 * x2) * v2 - x2;
        x3 = x[idx] + 0.5 * dt * dx;
        v3 = v[idx] + 0.5 * dt * dv;
        dx = v3;
        dv = mu[idx] * (1 - x3 * x3) * v3 - x3;
        x4 = x[idx] + dt * dx;
        v4 = v[idx] + dt * dv;
        x[idx] += dt / 6.0f * (dx + 2 * v2 + 2 * v3 + v4);
        v[idx] += dt / 6.0f * (dv + 2 * dv + 2 * dv + dv);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t n = x.size(0);
    vdp_rk4_kernel<<<(n + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), n, steps, dt);
    cudaDeviceSynchronize();
}
