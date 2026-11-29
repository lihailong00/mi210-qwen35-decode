#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend)
        return 2;
    std::ofstream out(argv[1], std::ios::binary);
    std::mt19937 rng(29119);
    std::uniform_real_distribution<float> dist(-1, 1);
    int fail = 0;
    for (auto shape : {std::array<int, 2>{4608, 64}, std::array<int, 2>{64, 2304}, std::array<int, 2>{2304, 128}}) {
        const int K = shape[0], M = shape[1];
        for (int N : {1, 2, 3, 4, 8, 9}) {
            auto ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
            auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
            auto y = ggml_mul_mat(ctx, w, x);
            ggml_set_output(y);
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf)
                return 3;
            std::vector<float> a(K * M), b(K * N), got(M * N);
            for (auto &v : a)
                v = dist(rng);
            for (auto &v : b)
                v = dist(rng);
            ggml_backend_tensor_set(w, a.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(x, b.data(), 0, ggml_nbytes(x));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
                return 4;
            ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
            double err2 = 0, ref2 = 0, max_abs = 0;
            for (int n = 0; n < N; n++)
                for (int m = 0; m < M; m++) {
                    double sum = 0;
                    for (int k = 0; k < K; k++)
                        sum += double(a[m * K + k]) * b[n * K + k];
                    const double e = double(got[n * M + m]) - sum;
                    err2 += e * e;
                    ref2 += sum * sum;
                    max_abs = std::max(max_abs, std::abs(e));
                    if (!std::isfinite(got[n * M + m]))
                        fail++;
                }
            const double rel = std::sqrt(err2 / ref2);
            if (rel > 2e-6)
                fail++;
            std::fprintf(stderr, "THIN K=%d M=%d N=%d nrmse=%.10g max_abs=%.10g\n", K, M, N, rel, max_abs);
            out.write((const char *)got.data(), ggml_nbytes(y));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
    out.close();
    return fail || !out ? 5 : 0;
}
