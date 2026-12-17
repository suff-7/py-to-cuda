#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x1, v1, x2, v2, x3, v3, x4, v4;
    float k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;

    x1 = x[idx];
    v1 = v[idx];
    for (int64_t i = 0; i < steps; ++i) {
        k1x = v1;
        k1v = mu[idx] * (1 - x1 * x1) * v1 - x1;
        x2 = x1 + 0.5 * dt * k1x;
        v2 = v1 + 0.5 * dt * k1v;
        k2x = v2;
        k2v = mu[idx] * (1 - x2 * x2) * v2 - x2;
        x3 = x1 + 0.5 * dt * k2x;
        v3 = v1 + 0.5 * dt * k2v;
        k3x = v3;
        k3v = mu[idx] * (1 - x3 * x3) * v3 - x3;
        x4 = x1 + dt * k3x;
        v4 = v1 + dt * k3v;
        k4x = v4;
        k4v = mu[idx] * (1 - x4 * x4) * v4 - x4;
        x1 = x1 + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v1 = v1 + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
    x[idx] = x1;
    v[idx] = v1;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    vdp_rk4_kernel<<<(x.size(0) + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
}
