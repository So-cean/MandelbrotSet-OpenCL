#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t error__ = (call); \
    if (error__ != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error__)); \
} while (0)

__global__ void mandelbrot_kernel(
    uint32_t* output, int width, int height, int max_iter,
    float center_x, float center_y, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float nx = (static_cast<float>(x) + 0.5f) / width - 0.5f;
    const float ny = 0.5f - (static_cast<float>(y) + 0.5f) / height;
    const float cr = center_x + nx * 4.0f * aspect * scale;
    const float ci = center_y + ny * 4.0f * scale;
    float zr = 0.0f, zi = 0.0f;
    uint32_t count = 0;
    for (int i = 0; i < max_iter; ++i) {
        const float zr2 = zr * zr;
        const float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        ++count;
    }
    output[y * width + x] = count;
}

struct Result {
    double kernel_mean_ms;
    double kernel_median_ms;
    double kernel_p95_ms;
    double wall_mean_ms;
    double fps;
    double mpixels_per_second;
    double billion_iterations_per_second;
    double average_iterations_per_pixel;
    uint64_t checksum;
};

Result run_case(int width, int height, int max_iter, int warmup, int frames) {
    const size_t pixel_count = static_cast<size_t>(width) * height;
    uint32_t* device_output = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_output), pixel_count * sizeof(uint32_t)));
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    for (int i = 0; i < warmup; ++i) {
        mandelbrot_kernel<<<grid, block>>>(device_output, width, height, max_iter, 0.0f, 1.0f, 0.25f);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> kernel_times;
    kernel_times.reserve(frames);
    double wall_total_ms = 0.0;
    for (int i = 0; i < frames; ++i) {
        const auto wall_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(start));
        mandelbrot_kernel<<<grid, block>>>(device_output, width, height, max_iter, 0.0f, 1.0f, 0.25f);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        const auto wall_stop = std::chrono::steady_clock::now();
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        kernel_times.push_back(elapsed_ms);
        wall_total_ms += std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();
    }

    std::vector<uint32_t> host_output(pixel_count);
    CUDA_CHECK(cudaMemcpy(host_output.data(), device_output, pixel_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const uint64_t checksum = std::accumulate(host_output.begin(), host_output.end(), uint64_t{0});
    const double mean_ms = std::accumulate(kernel_times.begin(), kernel_times.end(), 0.0) / frames;
    std::sort(kernel_times.begin(), kernel_times.end());
    const double median_ms = kernel_times[kernel_times.size() / 2];
    const double p95_ms = kernel_times[static_cast<size_t>(std::ceil(kernel_times.size() * 0.95)) - 1];
    const double seconds = mean_ms / 1000.0;
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device_output));
    return {
        mean_ms,
        median_ms,
        p95_ms,
        wall_total_ms / frames,
        1000.0 / mean_ms,
        pixel_count / seconds / 1e6,
        checksum / seconds / 1e9,
        static_cast<double>(checksum) / pixel_count,
        checksum
    };
}

int main(int argc, char** argv) {
    const int frames = argc > 1 ? std::stoi(argv[1]) : 100;
    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::cout << "device=" << properties.name
              << " compute_capability=" << properties.major << '.' << properties.minor
              << " frames=" << frames << '\n';
    for (const auto [width, height] : std::vector<std::pair<int, int>>{{1280, 720}, {1920, 1080}, {3840, 2160}}) {
        const Result result = run_case(width, height, 256, 10, frames);
        std::cout << std::fixed << std::setprecision(3)
                  << width << 'x' << height
                  << " kernel_ms=" << result.kernel_mean_ms
                  << " median_ms=" << result.kernel_median_ms
                  << " p95_ms=" << result.kernel_p95_ms
                  << " wall_ms=" << result.wall_mean_ms
                  << " fps=" << result.fps
                  << " Mpixel/s=" << result.mpixels_per_second
                  << " Giter/s=" << result.billion_iterations_per_second
                  << " avg_iter=" << result.average_iterations_per_pixel
                  << " checksum=" << result.checksum << '\n';
    }
}
