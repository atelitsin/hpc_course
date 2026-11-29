#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <vector>



#ifndef _OPENMP
#error "Соберите с флагом -fopenmp, иначе параллельная версия будет работать последовательно"
#endif

inline std::vector<int> generate_matrix(std::size_t rows, std::size_t columns, int min_val, int max_val,
                                 unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> distrib(min_val, max_val);

    std::vector<int> matrix(rows * columns);
    for (int &x : matrix) {
        x = distrib(gen);
    }
    return matrix;
}

inline int reference_max_of_mins(const int *matrix, std::size_t rows, std::size_t columns) {
    int best = std::numeric_limits<int>::lowest();
    for (std::size_t i = 0; i < rows; ++i) {
        const int *row = matrix + i * columns;
        best = std::max(best, *std::min_element(row, row + columns));
    }
    return best;
}

template <typename Run>
bool bench(const char *variant, Run run, std::size_t n, int threads, int reps, int ref) {
    omp_set_num_threads(threads);

    // Косвенный вызов сохраняет каждое интегрирование при оптимизации Release.
    auto volatile invoke = +[](Run& operation) { return operation(); };
    invoke(run);
    constexpr double minimum_seconds = 0.002;
    std::size_t calls = 1;
    for (int rep = 1; rep <= reps; ++rep) {
        double elapsed;
        for (;;) {
            const double start = omp_get_wtime();
            for (std::size_t i = 0; i < calls; ++i) {
                if (invoke(run) != ref) {
                    std::cerr << "Ошибка проверки: " << variant << ", n=" << n
                              << ", потоков " << threads << '\n';
                    return false;
                }
            }
            elapsed = omp_get_wtime() - start;
            if (elapsed >= minimum_seconds) break;
            calls *= 2;
        }
        std::cout << variant << "," << n << "," << threads << "," << rep << ","
                  << elapsed / calls << "," << calls << "\n";
    }
    return true;
}

inline std::vector<std::size_t> parse_sizes(const char *s) {
    std::vector<std::size_t> sizes;
    char *end = nullptr;
    while (*s) {
        sizes.push_back(std::strtoull(s, &end, 10));
        if (end == s) break;
        s = (*end == ',') ? end + 1 : end;
    }
    return sizes;
}
