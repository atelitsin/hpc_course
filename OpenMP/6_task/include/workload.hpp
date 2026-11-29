#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

inline std::vector<int> make_workload(std::size_t n, int light_steps = 16,
                                      int heavy_steps = 256, unsigned heavy_percent = 25) {
    std::vector<int> steps(n, light_steps);
    const std::size_t heavy_count = (n / 100) * heavy_percent +
                                    (n % 100) * heavy_percent / 100;
    for (std::size_t i = n - heavy_count; i < n; ++i) {
        steps[i] = heavy_steps;
    }
    return steps;
}

inline double compute_item(std::size_t i, int steps) {
    double value = 1.0 + static_cast<double>(i % 17);
    for (int step = 0; step < steps; ++step) {
        value = std::sqrt(value + 1.0 + step);
    }
    return value;
}

// out уже имеет ту же длину, что steps.
inline void run_sequential(const std::vector<int>& steps, std::vector<double>& out) {
    // TODO 1: обойти индексы и записать результат compute_item(i, steps[i]) в out[i].
    for (size_t i = 0; i < steps.size(); i++) {
        out[i] = compute_item(i, steps[i]);
    }
}

inline void run_parallel(const std::vector<int>& steps, std::vector<double>& out) {
// TODO 2: распределить тот же обход между потоками с помощью schedule(runtime).
#pragma omp parallel for schedule(runtime)
    for (size_t i = 0; i < steps.size(); i++) {
        out[i] = compute_item(i, steps[i]);
    }
}
