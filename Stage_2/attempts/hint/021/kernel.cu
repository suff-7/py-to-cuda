#include <torch/extension.h>
#include <cublas_v2.h>

__global__ void vdp_rk4_kernel(const float* mu, float* x, float* v, int N, int steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float mu_val = mu[idx];
    float x_val = x[idx];
    float v_val = v[idx];

    for (int step = 0; step < steps; ++step) {
        float k1x = v_val;
        float k1v = mu_val * (1 - x_val * x_val) * v_val - x_val;
        float x2 = x_val + 0.5 * dt * k1x;
        float v2 = v_val + 0.5 * dt * k1v;
        float k2x = v2;
        float k2v = mu_val * (1 - x2 * x2) * v2 - x2;
        float x3 = x_val + 0.5 * dt * k2x;
        float v3 = v_val + 0.5 * dt * k2v;
        float k3x = v3;
        float k3v = mu_val * (1 - x3 * x3) * v3 - x3;
        float x4 = x_val + dt * k3x;
        float v4 = v_val + dt * k3v;
        float k4x = v4;
        float k4v = mu_val * (1 - x4 * x4) * v4 - x4;

        x_val = x_val + dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_val = v_val + dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[idx] = x_val;
    v[idx] = v_val;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    int N = mu.size(0);
    const float* mu_ptr = mu.data_ptr<float>();
    float* x_ptr = x.data_ptr<float>();
    float* v_ptr = v.data_ptr<float>();

    int threads_per_block = 256;
    int blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    vdp_rk4_kernel<<<blocks_per_grid, threads_per_block>>>(mu_ptr, x_ptr, v_ptr, N, steps, dt);
}
