#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vdp_rk4_kernel(float* mu, float* x, float* v, int64_t steps, double dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float dxdt, dvdt, x2, v2, x3, v3, x4, v4, k1x, k1v, k2x, k2v, k3x, k3v, k4x, k4v;

    if (idx < x->size(0)) {
        float mu_val = mu[idx];
        for (int64_t s = 0; s < steps; ++s) {
            k1x = v[idx];
            k1v = mu_val * (1 - x[idx] * x[idx]) * v[idx] - x[idx];
            x2 = x[idx] + 0.5 * dt * k1x;
            v2 = v[idx] + 0.5 * dt * k1v;
            k2x = v2;
            k2v = mu_val * (1 - x2 * x2) * v2 - x2;
            x3 = x[idx] + 0.5 * dt * k2x;
            v3 = v[idx] + 0.5 * dt * k2v;
            k3x = v3;
            k3v = mu_val * (1 - x3 * x3) * v3 - x3;
            x4 = x[idx] + dt * k3x;
            v4 = v[idx] + dt * k3v;
            k4x = v4;
            k4v = mu_val * (1 - x4 * x4) * v4 - x4;
            x[idx] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
            v[idx] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
        }
    }
}

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    vdp_rk4_kernel<<<(x.size(0) + 255) / 256, 256>>>(mu.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(), steps, dt);
    cudaDeviceSynchronize();
}
