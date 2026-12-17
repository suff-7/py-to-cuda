#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* __restrict__ mu, float* __restrict__ x, float* __restrict__ v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= steps * x->size(0)) return;

    int n = x->size(0);
    int step_idx = idx / n;
    int osc_idx = idx % n;

    float dxdt, dvdt, x2, v2, x3, v3, x4, v4;
    float k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;

    float m = mu[osc_idx];
    float x_val = x[osc_idx * steps + step_idx];
    float v_val = v[osc_idx * steps + step_idx];

    for (int i = 0; i < steps; ++i) {
        k1x = v_val;
        k1v = m * (1 - x_val * x_val) * v_val - x_val;
        x2 = x_val + 0.5 * dt * k1x;
        v2 = v_val + 0.5 * dt * k1v;
        k2x = v2;
        k2v = m * (1 - x2 * x2) * v2 - x2;
        x3 = x_val + 0.5 * dt * k2x;
        v3 = v_val + 0.5 * dt * k2v;
        k3x = v3;
        k3v = m * (1 - x3 * x3) * v3 - x3;
        x4 = x_val + dt * k3x;
        v4 = v_val + dt * k3v;
        k4x = v4;
        k4v = m * (1 - x4 * x4) * v4 - x4;

        x_val += dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_val += dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[osc_idx * steps + step_idx] = x_val;
    v[osc_idx * steps + step_idx] = v_val;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int n = x.size(0);
    int threads_per_block = 256;
    int blocks_per_grid = (n * steps + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
}
