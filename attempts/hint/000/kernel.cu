#include <torch/extension.h>

__global__ void vdp_rk4_kernel(torch::PackedTensorAccessor32<float, 1> mu, torch::PackedTensorAccessor32<float, 1> x, torch::PackedTensorAccessor32<float, 1> v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x.size(0)) return;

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

        x_val = x_val + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_val = v_val + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[idx] = x_val;
    v[idx] = v_val;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    auto mu_accessor = mu.accessor<float, 1>();
    auto x_accessor = x.accessor<float, 1>();
    auto v_accessor = v.accessor<float, 1>();

    int num_threads = 256;
    int num_blocks = (x.size(0) + num_threads - 1) / num_threads;

    vdp_rk4_kernel<<<num_blocks, num_threads>>>(mu_accessor, x_accessor, v_accessor, steps, dt);
}
