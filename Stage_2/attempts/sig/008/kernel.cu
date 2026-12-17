#include <torch/extension.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int64_t N, int64_t steps, float dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float dxdt, dvdt, x2, v2, x3, v3, x4, v4;
    for (int64_t s = 0; s < steps; ++s) {
        dxdt = v[idx];
        dvdt = mu[idx] * (1.0f - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5f * dt * dxdt;
        v2 = v[idx] + 0.5f * dt * dvdt;
        dxdt = v2;
        dvdt = mu[idx] * (1.0f - x2 * x2) * v2 - x2;
        x3 = x[idx] + 0.5f * dt * dxdt;
        v3 = v[idx] + 0.5f * dt * dvdt;
        dxdt = v3;
        dvdt = mu[idx] * (1.0f - x3 * x3) * v3 - x3;
        x4 = x[idx] + dt * dxdt;
        v4 = v[idx] + dt * dvdt;
        x[idx] += dt / 6.0f * (dxdt + 2.0f * (v2 + v3) + x4);
        v[idx] += dt / 6.0f * (dvdt + 2.0f * (v2 + v3) + v4);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int64_t N = x.numel();
    auto mu_ptr = mu.data_ptr<float>();
    auto x_ptr = x.data_ptr<float>();
    auto v_ptr = v.data_ptr<float>();
    float dt_float = static_cast<float>(dt);

    const int64_t threads_per_block = 256;
    const int64_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_ptr, x_ptr, v_ptr, N, steps, dt_float);
}
