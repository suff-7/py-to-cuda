#include <torch/extension.h>

__global__ void vdp_rk4_kernel(torch::PackedTensorAccessor<float, 1> mu, torch::PackedTensorAccessor<float, 1> x, torch::PackedTensorAccessor<float, 1> v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x.size(0)) return;

    float mui = mu[idx];
    float xi = x[idx];
    float vi = v[idx];

    for (int64_t step = 0; step < steps; ++step) {
        float k1x = vi;
        float k1v = mui * (1 - xi * xi) * vi - xi;
        float x2 = xi + 0.5 * dt * k1x;
        float v2 = vi + 0.5 * dt * k1v;
        float k2x = v2;
        float k2v = mui * (1 - x2 * x2) * v2 - x2;
        float x3 = xi + 0.5 * dt * k2x;
        float v3 = vi + 0.5 * dt * k2v;
        float k3x = v3;
        float k3v = mui * (1 - x3 * x3) * v3 - x3;
        float x4 = xi + dt * k3x;
        float v4 = vi + dt * k3v;
        float k4x = v4;
        float k4v = mui * (1 - x4 * x4) * v4 - x4;

        xi = xi + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
        vi = vi + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
    }

    x[idx] = xi;
    v[idx] = vi;
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    vdp_rk4_kernel<<<(x.size(0) + 255) / 256, 256>>>(mu.packed_accessor<float, 1>(), x.packed_accessor<float, 1>(), v.packed_accessor<float, 1>(), steps, dt);
}
