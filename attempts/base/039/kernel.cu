#include <torch/extension.h>
#include <vector>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().type() == torch::kCUDA, #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT32(x) TORCH_CHECK(x.dtype() == torch::kFloat32, #x " must be a float32 tensor")

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    CHECK_CUDA(mu);
    CHECK_CUDA(x);
    CHECK_CUDA(v);
    CHECK_CONTIGUOUS(mu);
    CHECK_CONTIGUOUS(x);
    CHECK_CONTIGUOUS(v);
    CHECK_FLOAT32(mu);
    CHECK_FLOAT32(x);
    CHECK_FLOAT32(v);

    auto mu_ptr = mu.data_ptr<float>();
    auto x_ptr = x.data_ptr<float>();
    auto v_ptr = v.data_ptr<float>();

    const int64_t N = x.numel();
    const float dt_f = static_cast<float>(dt);

    #pragma omp parallel for
    for (int64_t i = 0; i < N; ++i) {
        float x_i = x_ptr[i];
        float v_i = v_ptr[i];
        float mu_i = mu_ptr[i];

        for (int64_t s = 0; s < steps; ++s) {
            float k1x = v_i;
            float k1v = mu_i * (1 - x_i * x_i) * v_i - x_i;
            float x2 = x_i + 0.5f * dt_f * k1x;
            float v2 = v_i + 0.5f * dt_f * k1v;
            float k2x = v2;
            float k2v = mu_i * (1 - x2 * x2) * v2 - x2;
            float x3 = x_i + 0.5f * dt_f * k2x;
            float v3 = v_i + 0.5f * dt_f * k2v;
            float k3x = v3;
            float k3v = mu_i * (1 - x3 * x3) * v3 - x3;
            float x4 = x_i + dt_f * k3x;
            float v4 = v_i + dt_f * k3v;
            float k4x = v4;
            float k4v = mu_i * (1 - x4 * x4) * v4 - x4;

            x_i = x_i + dt_f / 6.0f * (k1x + 2 * k2x + 2 * k3x + k4x);
            v_i = v_i + dt_f / 6.0f * (k1v + 2 * k2v + 2 * k3v + k4v);
        }

        x_ptr[i] = x_i;
        v_ptr[i] = v_i;
    }
}
