#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__global__ void vdp_rk4_kernel(torch::PackedTensorAccessor32<float, 1> mu, torch::PackedTensorAccessor32<float, 1> x, torch::PackedTensorAccessor32<float, 1> v, int64_t steps, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= x.size(0)) return;

    float mu_i = mu[i];
    float x_i = x[i];
    float v_i = v[i];

    for (int s = 0; s < steps; ++s) {
        float k1x = v_i;
        float k1v = mu_i * (1 - x_i * x_i) * v_i - x_i;
        float x2 = x_i + 0.5 * dt * k1x;
        float v2 = v_i + 0.5 * dt * k1v;
        float k2x = v2;
        float k2v = mu_i * (1 - x2 * x2) * v2 - x2;
        float x3 = x_i + 0.5 * dt * k2x;
        float v3 = v_i + 0.5 * dt * k2v;
        float k3x = v3;
        float k3v = mu_i * (1 - x3 * x3) * v3 - x3;
        float x4 = x_i + dt * k3x;
        float v4 = v_i + dt * k3v;
        float k4x = v4;
        float k4v = mu_i * (1 - x4 * x4) * v4 - x4;
        x_i = x_i + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        v_i = v_i + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[i] = x_i;
    v[i] = v_i;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    auto mu_acc = mu.accessor<float, 1>();
    auto x_acc = x.accessor<float, 1>();
    auto v_acc = v.accessor<float, 1>();

    const int num_threads = 256;
    const int num_blocks = (x.numel() + num_threads - 1) / num_threads;

    vdp_rk4_kernel<<<num_blocks, num_threads>>>(mu_acc, x_acc, v_acc, steps, dt);
}
