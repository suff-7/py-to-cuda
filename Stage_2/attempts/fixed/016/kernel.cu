#include <torch/extension.h>

__global__ void vdp_rk4_kernel(float* mu, float* x, float* v, int64_t steps, float dt) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x->numel()) return;

    float dxdt, dvdt, x2, v2, x3, v3, x4, v4;
    for (int64_t s = 0; s < steps; ++s) {
        dxdt = v[idx];
        dvdt = mu[idx] * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
        x2 = x[idx] + 0.5f * dt * dxdt;
        v2 = v[idx] + 0.5f * dt * dvdt;
        dxdt = v2;
        dvdt = mu[idx] * (1 - x2 * x2) * v2 - x2;
        x3 = x[idx] + 0.5f * dt * dxdt;
        v3 = v[idx] + 0.5f * dt * dvdt;
        dxdt = v3;
        dvdt = mu[idx] * (1 - x3 * x3) * v3 - x3;
        x4 = x[idx] + dt * dxdt;
        v4 = v[idx] + dt * dvdt;
        x[idx] += dt / 6.0f * (dxdt + 2.0f * (v2 + v3) + x4);
        v[idx] += dt / 6.0f * (dvdt + 2.0f * (v2 + v3) + v4);
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    float dt_f = static_cast<float>(dt);
    int64_t N = x.numel();
    vdp_rk4_kernel<<<(N + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt_f);
    torch::cuda::current_stream().synchronize();
}
