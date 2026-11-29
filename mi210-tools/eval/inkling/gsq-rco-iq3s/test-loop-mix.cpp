#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend)
        return 2;
    std::ofstream out(argv[1], std::ios::binary);
    std::mt19937 rng(29012);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int cases = 0;
    for (int rows : {2, 3, 4, 5})
        for (int nq : {1, 2, 3})
            for (int tokens : {1, 7, 512}) {
                ggml_init_params ip = {4 * 1024 * 1024, nullptr, true};
                ggml_context *ctx = ggml_init(ip);
                std::vector<ggml_tensor *> inputs;
                for (int i = 0; i < rows; ++i)
                    inputs.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2304, 1, tokens));
                ggml_tensor *q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, nq);
                ggml_tensor *states = inputs[0];
                for (int i = 1; i < rows; ++i)
                    states = ggml_concat(ctx, inputs[i], states, 1);
                ggml_tensor *norm = ggml_rms_norm(ctx, states, 1e-6f);
                ggml_tensor *query = ggml_repeat(ctx, q, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2304, nq, tokens));
                ggml_tensor *scores = ggml_mul_mat(ctx, norm, query);
                ggml_tensor *sm = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(2304.0f), 0.0f);
                ggml_tensor *result = ggml_mul_mat(ctx, sm, ggml_cont(ctx, ggml_transpose(ctx, norm)));
                ggml_set_output(result);
                ggml_cgraph *graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, result);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                if (!buf)
                    return 3;
                inputs.push_back(q);
                for (ggml_tensor *x : inputs) {
                    std::vector<float> values(ggml_nelements(x));
                    for (auto &v : values)
                        v = 2.0f * dist(rng);
                    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
                }
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
                    return 4;
                std::vector<float> data(ggml_nelements(result));
                ggml_backend_tensor_get(result, data.data(), 0, ggml_nbytes(result));
                out.write((const char *)data.data(), ggml_nbytes(result));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                ++cases;
            }
    ggml_backend_free(backend);
    out.close();
    fprintf(stderr, "mix operator cases: %d\n", cases);
    return out ? 0 : 5;
}
