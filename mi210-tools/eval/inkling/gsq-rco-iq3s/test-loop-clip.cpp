#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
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
    std::mt19937 rng(29011);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int cases = 0;
    for (int cols : {16, 128})
        for (int rows : {8, 24})
            for (int tokens : {1, 7, 512})
                for (bool weighted : {false, true})
                    for (float magnitude : {0.01f, 10.0f}) {
                        ggml_init_params ip = {4 * 1024 * 1024, nullptr, true};
                        ggml_context *ctx = ggml_init(ip);
                        ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, rows, tokens);
                        ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
                        ggml_tensor *input = weighted ? ggml_mul(ctx, x, w) : x;
                        ggml_tensor *norm = ggml_l2_norm(ctx, input, 1.0f);
                        ggml_tensor *result = ggml_scale(ctx, norm, 1.0f);
                        ggml_set_output(result);
                        ggml_cgraph *graph = ggml_new_graph(ctx);
                        ggml_build_forward_expand(graph, result);
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                        if (!buf)
                            return 3;
                        std::vector<float> data(ggml_nelements(x)), weights(ggml_nelements(w));
                        for (auto &v : data)
                            v = magnitude * dist(rng);
                        for (auto &v : weights)
                            v = dist(rng);
                        data[0] = 0.0f;
                        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
                        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
                        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
                            return 4;
                        ggml_backend_tensor_get(result, data.data(), 0, ggml_nbytes(result));
                        out.write((const char *)data.data(), ggml_nbytes(result));
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        ++cases;
                    }
    ggml_backend_free(backend);
    out.close();
    fprintf(stderr, "clip operator cases: %d\n", cases);
    return out ? 0 : 5;
}
