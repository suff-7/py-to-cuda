#include <torch/extension.h>
#include <cublas_v2.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().type() == torch::kCUDA, #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    CHECK_CUDA(mu);
    CHECK_CUDA(x);
    CHECK_CUDA(v);
    CHECK_CONTIGUOUS(mu);
    CHECK_CONTIGUOUS(x);
    CHECK_CONTIGUOUS(v);

    const int64_t N = mu.numel();
    const float* mu_ptr = mu.data_ptr<float>();
    float* x_ptr = x.data_ptr<float>();
    float* v_ptr = v.data_ptr<float>();

    for (int64_t step = 0; step < steps; ++step) {
        for (int64_t i = 0; i < N; ++i) {
            float k1x = v_ptr[i];
            float k1v = mu_ptr[i] * (1 - x_ptr[i] * x_ptr[i]) * v_ptr[i] - x_ptr[i];

            float x2 = x_ptr[i] + 0.5f * dt * k1x;
            float v2 = v_ptr[i] + 0.5f * dt * k1v;

            float k2x = v2;
            float k2v = mu_ptr[i] * (1 - x2 * x2) * v2 - x2;

            float x3 = x_ptr[i] + 0.5f * dt * k2x;
            float v3 = v_ptr[i] + 0.5f * dt * k2v;

            float k3x = v3;
            float k3v = mu_ptr[i] * (1 - x3 * x3) * v3 - x3;

            float x4 = x_ptr[i] + dt * k3x;
            float v4 = v_ptr[i] + dt * k3v;

            float k4x = v4;
            float k4v = mu_ptr[i] * (1 - x4 * x4) * v4 - x4;

            x_ptr[i] += dt / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
            v_ptr[i] += dt / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
        }
    }
}
