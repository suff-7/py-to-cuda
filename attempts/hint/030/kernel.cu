#include <torch/extension.h>
#include <vector>

void vdp_rk4(torch::Tensor mu, torch::Tensor x, torch::Tensor v, int64_t steps, double dt) {
    const int N = mu.size(0);
    auto* mu_ptr = mu.data_ptr<float>();
    auto* x_ptr = x.data_ptr<float>();
    auto* v_ptr = v.data_ptr<float>();

    #pragma unroll
    for (int i = 0; i < N; ++i) {
        float mu_i = mu_ptr[i];
        float x_i = x_ptr[i];
        float v_i = v_ptr[i];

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

            x_i += dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x);
            v_i += dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
        }

        x_ptr[i] = x_i;
        v_ptr[i] = v_i;
    }
}
