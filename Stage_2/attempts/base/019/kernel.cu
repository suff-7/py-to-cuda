#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t n, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float dxdt, dvdt, k1x, k1v, x2, v2, k2x, k2v, x3, v3, k3x, k3v, x4, v4, k4x, k4v;

    for (int64_t step = 0; step < steps; ++step) {
        dxdt = v[idx];
        dvdt = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5 * dt * dxdt;
        v2 = v[idx] + 0.5 * dt * dvdt;
        k1x = dxdt;
        k1v = dvdt;

        dxdt = v2;
        dvdt = mu[idx] * (1 - x2 * x2) * v2 - x2;
        x3 = x[idx] + 0.5 * dt * dxdt;
        v3 = v[idx] + 0.5 * dt * dvdt;
        k2x = dxdt;
        k2v = dvdt;

        dxdt = v3;
        dvdt = mu[idx] * (1 - x3 * x3) * v3 - x3;
        x4 = x[idx] + dt * dxdt;
        v4 = v[idx] + dt * dvdt;
        k3x = dxdt;
        k3v = dvdt;

        dxdt = v4;
        dvdt = mu[idx] * (1 - x4 * x4) * v4 - x4;
        k4x = dxdt;
        k4v = dvdt;

        x[idx] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v[idx] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t n = x.numel();
    const float* mu_data = mu.data_ptr<float>();
    float* x_data = x.data_ptr<float>();
    float* v_data = v.data_ptr<float>();

    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_data, x_data, v_data, n, steps, dt);
}
