#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

constexpr int kWidth = 3840;
constexpr int kHeight = 2160;
constexpr int kMaxIterations = 256;
constexpr int kTileRows = 4;

inline uint32_t mandelbrot_pixel(int x, int y) {
    const float aspect = static_cast<float>(kWidth) / static_cast<float>(kHeight);
    const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(kWidth) - 0.5f;
    const float ny = 0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(kHeight);
    const float cr = nx * 4.0f * aspect * 0.25f;
    const float ci = 1.0f + ny * 4.0f * 0.25f;
    float zr = 0.0f;
    float zi = 0.0f;
    uint32_t count = 0;
    for (int iteration = 0; iteration < kMaxIterations; ++iteration) {
        const float zr2 = zr * zr;
        const float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        ++count;
    }
    return count;
}

class PersistentWorkers {
public:
    explicit PersistentWorkers(int thread_count)
        : thread_count_(thread_count),
          output_(static_cast<size_t>(kWidth) * kHeight),
          start_(thread_count + 1),
          finish_(thread_count + 1) {
        workers_.reserve(thread_count_);
        for (int index = 0; index < thread_count_; ++index) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    PersistentWorkers(const PersistentWorkers&) = delete;
    PersistentWorkers& operator=(const PersistentWorkers&) = delete;

    ~PersistentWorkers() {
        stop_.store(true, std::memory_order_relaxed);
        start_.arrive_and_wait();
        for (auto& worker : workers_) worker.join();
    }

    void render_frame() {
        next_row_.store(0, std::memory_order_relaxed);
        start_.arrive_and_wait();
        finish_.arrive_and_wait();
    }

    uint64_t checksum() const {
        return std::accumulate(output_.begin(), output_.end(), uint64_t{0});
    }

private:
    void worker_loop() {
        while (true) {
            start_.arrive_and_wait();
            if (stop_.load(std::memory_order_relaxed)) return;
            while (true) {
                const int first_row = next_row_.fetch_add(kTileRows, std::memory_order_relaxed);
                if (first_row >= kHeight) break;
                const int last_row = std::min(first_row + kTileRows, kHeight);
                for (int y = first_row; y < last_row; ++y) {
                    const size_t row = static_cast<size_t>(y) * kWidth;
                    for (int x = 0; x < kWidth; ++x) {
                        output_[row + x] = mandelbrot_pixel(x, y);
                    }
                }
            }
            finish_.arrive_and_wait();
        }
    }

    int thread_count_;
    std::vector<uint32_t> output_;
    std::vector<std::thread> workers_;
    std::atomic<int> next_row_{0};
    std::atomic<bool> stop_{false};
    std::barrier<> start_;
    std::barrier<> finish_;
};

struct Result {
    int threads;
    double mean_ms;
    double median_ms;
    double p95_ms;
    double fps;
    double speedup;
    double efficiency;
    double billion_iterations_per_second;
    uint64_t checksum;
};

Result run_case(int thread_count, int warmup, int frames, double baseline_ms) {
    PersistentWorkers pool(thread_count);
    for (int frame = 0; frame < warmup; ++frame) pool.render_frame();

    std::vector<double> samples;
    samples.reserve(frames);
    for (int frame = 0; frame < frames; ++frame) {
        const auto start = std::chrono::steady_clock::now();
        pool.render_frame();
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }

    const uint64_t checksum = pool.checksum();
    const double mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    std::sort(samples.begin(), samples.end());
    const double median_ms = samples[samples.size() / 2];
    const double p95_ms = samples[static_cast<size_t>(std::ceil(samples.size() * 0.95)) - 1];
    const double speedup = baseline_ms > 0.0 ? baseline_ms / median_ms : 1.0;
    return {
        thread_count,
        mean_ms,
        median_ms,
        p95_ms,
        1000.0 / median_ms,
        speedup,
        speedup / thread_count * 100.0,
        checksum / (median_ms / 1000.0) / 1e9,
        checksum,
    };
}

}  // namespace

int main(int argc, char** argv) {
    const int frames = argc > 1 ? std::stoi(argv[1]) : 20;
    const int warmup = argc > 2 ? std::stoi(argv[2]) : 5;
    if (frames <= 0 || warmup < 0) throw std::invalid_argument("frames must be positive and warmup non-negative");

    const unsigned hardware_threads = std::max(1u, std::thread::hardware_concurrency());
    std::cout << "hardware_threads=" << hardware_threads
              << " resolution=" << kWidth << 'x' << kHeight
              << " max_iter=" << kMaxIterations
              << " tile_rows=" << kTileRows
              << " frames=" << frames << '\n';

    std::vector<int> requested{1, 2, 4, 8, 16, 20, 28};
    requested.erase(std::remove_if(requested.begin(), requested.end(),
                                   [hardware_threads](int count) { return count > static_cast<int>(hardware_threads); }),
                    requested.end());
    if (requested.back() != static_cast<int>(hardware_threads)) requested.push_back(static_cast<int>(hardware_threads));

    double baseline_ms = 0.0;
    for (const int thread_count : requested) {
        const Result result = run_case(thread_count, warmup, frames, baseline_ms);
        if (thread_count == 1) baseline_ms = result.median_ms;
        std::cout << std::fixed << std::setprecision(3)
                  << "threads=" << result.threads
                  << " mean_ms=" << result.mean_ms
                  << " median_ms=" << result.median_ms
                  << " p95_ms=" << result.p95_ms
                  << " fps=" << result.fps
                  << " speedup=" << result.speedup
                  << " efficiency_pct=" << result.efficiency
                  << " Giter/s=" << result.billion_iterations_per_second
                  << " checksum=" << result.checksum << '\n';
    }
}
