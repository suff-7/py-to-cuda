#include <torch/extension.h>
#include <cstddef>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= steps * x->size(0)) return;

    int i = idx / x->size(0);
    int n = idx % x->size(0);

    float k1x = v[n];
    float k1v = mu[i] * (1 - x[n] * x[n]) * v[n] - x[n];
    float x2 = x[n] + 0.5 * dt * k1x;
    float v2 = v[n] + 0.5 * dt * k1v;
    float k2x = v2;
    float k2v = mu[i] * (1 - x2 * x2) * v2 - x2;
    float x3 = x[n] + 0.5 * dt * k2x;
    float v3 = v[n] + 0.5 * dt * k2v;
    float k3x = v3;
    float k3v = mu[i] * (1 - x3 * x3) * v3 - x3;
    float x4 = x[n] + dt * k3x;
    float v4 = v[n] + dt * k3v;
    float k4x = v4;
    float k4v = mu[i] * (1 - x4 * x4) * v4 - x4;

    x[n] += dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
    v[n] += dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t total_elements = steps * x.size(0);
    const float* mu_data = mu.data_ptr<float>();
    float* x_data = x.data_ptr<float>();
    float* v_data = v.data_ptr<float>();

    vdp_rk4_kernel<<<(total_elements + 255) / 256, 256>>>(mu_data, x_data, v_data, steps, dt);
}
