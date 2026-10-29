// Standalone FiLM microbenchmark, not an ONNX Runtime custom operator.
// Layout: contiguous FP32 [channels, subcarriers, 2]; disjoint input/output.
// Separate multiply/add preserves FP32 rounding; no FMA or fast-math.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using Kernel = void (*)(const float*, const float*, const float*, float*, int, int);

__declspec(noinline) void film_scalar(const float* x, const float* scale,
    const float* bias, float* y, int channels, int width) {
    for (int c = 0; c < channels; ++c) {
        const float gain = 1.0f + scale[c];
        #pragma loop(no_vector)
        for (int i = 0; i < width; ++i)
            y[c * width + i] = x[c * width + i] * gain + bias[c];
    }
}

__declspec(noinline) void film_compiler(const float* x, const float* scale,
    const float* bias, float* y, int channels, int width) {
    for (int c = 0; c < channels; ++c) {
        const float gain = 1.0f + scale[c];
        for (int i = 0; i < width; ++i)
            y[c * width + i] = x[c * width + i] * gain + bias[c];
    }
}

// Eight FP32 values per vector. Unaligned loads avoid alignment requirements;
// the scalar tail supports arbitrary positive subcarrier counts.
__declspec(noinline) void film_avx2(const float* x, const float* scale,
    const float* bias, float* y, int channels, int width) {
    for (int c = 0; c < channels; ++c) {
        const float gain = 1.0f + scale[c];
        const __m256 vg = _mm256_set1_ps(gain);
        const __m256 vb = _mm256_set1_ps(bias[c]);
        const int offset = c * width;
        int i = 0;
        for (; i + 8 <= width; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + offset + i);
            _mm256_storeu_ps(y + offset + i, _mm256_add_ps(_mm256_mul_ps(vx, vg), vb));
        }
        for (; i < width; ++i)
            y[offset + i] = x[offset + i] * gain + bias[c];
    }
}

int main(int argc, char** argv) {
    constexpr int channels = 32, width = 300 * 2, rounds = 31, calls = 20;
    const char* names[] = {"scalar", "compiler", "avx2"};
    Kernel kernels[] = {film_scalar, film_compiler, film_avx2};
    std::vector<float> x(channels * width), scale(channels), bias(channels);
    std::vector<float> reference(x.size()), output(x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.01f);
    for (int c = 0; c < channels; ++c) { scale[c] = float(c - 16) * 0.01f; bias[c] = float(c) * 0.005f; }
    // Include a non-vector-sized tail in correctness verification.
    for (int test_width : {1, 7, 8, 9, 600, 602}) {
        std::vector<float> input(channels * test_width, 0.375f);
        std::vector<float> expected(input.size()), actual(input.size());
        film_scalar(input.data(), scale.data(), bias.data(), expected.data(), channels, test_width);
        for (Kernel kernel : kernels) {
            kernel(input.data(), scale.data(), bias.data(), actual.data(), channels, test_width);
            if (expected != actual) return 2;
        }
    }
    film_scalar(x.data(), scale.data(), bias.data(), reference.data(), channels, width);
    std::vector<double> times[3];
    for (int round = 0; round < rounds; ++round) {
        for (int position = 0; position < 3; ++position) {
            const int variant = (round + position) % 3;
            const auto begin = std::chrono::steady_clock::now();
            for (int call = 0; call < calls; ++call)
                kernels[variant](x.data(), scale.data(), bias.data(), output.data(), channels, width);
            const auto end = std::chrono::steady_clock::now();
            times[variant].push_back(std::chrono::duration<double, std::micro>(end - begin).count() / calls);
            if (reference != output) return 3;
        }
    }
    std::ostream* stream = &std::cout;
    std::ofstream file;
    if (argc > 1) { file.open(argv[1]); if (!file) return 4; stream = &file; }
    auto& out = *stream;
    out << std::setprecision(9) << "{\n  \"scope\": \"Synthetic standalone FiLM kernel; not full ONNX inference\",\n"
        << "  \"threads\": 1, \"shape\": [32,300,2], \"exact_parity\": true,\n  \"median_us\": {";
    for (int v = 0; v < 3; ++v) {
        std::sort(times[v].begin(), times[v].end());
        out << (v ? ", " : "") << "\"" << names[v] << "\": " << times[v][rounds / 2];
    }
    out << "},\n  \"first_8_outputs\": [";
    for (int i = 0; i < 8; ++i) out << (i ? ", " : "") << output[i];
    out << "]\n}\n";
    return 0;
}
