#include <torch/extension.h>
#include <cublas_v2.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t n, int64_t steps, double dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float dx1, dv1, dx2, dv2, dx3, dv3, dx4, dv4;
    for (int64_t s = 0; s < steps; ++s) {
        dx1 = v[idx];
        dv1 = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        dx2 = v[idx] + 0.5f * dt * dx1;
        dv2 = mu[idx] * (1 - (x[idx] + 0.5f * dt * dx1) * (x[idx] + 0.5f * dt * dx1)) * (v[idx] + 0.5f * dt * dv1) - (x[idx] + 0.5f * dt * dx1);
        dx3 = v[idx] + 0.5f * dt * dx2;
        dv3 = mu[idx] * (1 - (x[idx] + 0.5f * dt * dx2) * (x[idx] + 0.5f * dt * dx2)) * (v[idx] + 0.5f * dt * dv2) - (x[idx] + 0.5f * dt * dx2);
        dx4 = v[idx] + dt * dx3;
        dv4 = mu[idx] * (1 - (x[idx] + dt * dx3) * (x[idx] + dt * dx3)) * (v[idx] + dt * dv3) - (x[idx] + dt * dx3);

        x[idx] += dt / 6.0f * (dx1 + 2 * dx2 + 2 * dx3 + dx4);
        v[idx] += dt / 6.0f * (dv1 + 2 * dv2 + 2 * dv3 + dv4);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t n = x.size(0);
    const float* mu_data = mu.data_ptr<float>();
    float* x_data = x.data_ptr<float>();
    float* v_data = v.data_ptr<float>();

    int64_t threads_per_block = 256;
    int64_t blocks_per_grid = (n + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_data, x_data, v_data, n, steps, dt);
}
