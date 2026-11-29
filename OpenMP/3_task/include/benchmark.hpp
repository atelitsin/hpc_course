#pragma once

#include <omp.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "integral.hpp"

constexpr double kPi = 3.14159265358979323846;

inline double heavy(double x) { return std::sin(x) * std::exp(-x); }

struct Problem {
    double a;
    double b;
    double exact;  // точное значение интеграла для проверки
};

// ∫_0^5 2x^2 dx = 2 * 5^3 / 3
inline const Problem kCheap{0.0, 5.0, 2.0 * 5.0 * 5.0 * 5.0 / 3.0};
// ∫_0^pi sin(x) e^{-x} dx = (1 + e^{-pi}) / 2
inline const Problem kHeavy{0.0, kPi, (1.0 + std::exp(-kPi)) / 2.0};

// ---------- бенчмарк ----------

// |x - y| <= rel_tol * |y|
inline bool close(double x, double y, double rel_tol) { return std::abs(x - y) <= rel_tol * std::abs(y); }

// Делает reps замеров и печатает строки CSV. Возвращает false, если результат неверный.
// Run: вызываемый объект без аргументов, возвращающий double.
template <typename Run>
bool bench(const char* variant, Run run, std::size_t n, int threads, int reps, double ref) {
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
                if (!close(invoke(run), ref, 1e-8)) {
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

// func передаётся шаблонным параметром: у каждой лямбды свой тип, поэтому компилятор
// встраивает вызов в цикл интегрирования (как и задумано при передаче функции шаблоном)
template <typename F>
int run_benchmark(F func, const Problem& p, const std::vector<std::size_t>& sizes, int reps, int max_threads) {
    for (std::size_t n : sizes) {
        // эталон для проверки параллельной версии: последовательная версия на этом же n
        const double ref = integrate_single_thread(func, p.a, p.b, n);
        // проверка самой численной схемы: близость к точному значению интеграла
        if (!close(ref, p.exact, 1e-5)) {
            std::cerr << "ОШИБКА: при n=" << n << " результат " << ref << " далёк от точного значения " << p.exact
                      << '\n';
            return 1;
        }

        auto run_seq = [&]() { return integrate_single_thread(func, p.a, p.b, n); };
        auto run_par = [&]() { return integrate_multi_thread(func, p.a, p.b, n); };

        // база: последовательная версия (threads = 1)
        if (!bench("seq", run_seq, n, 1, reps, ref)) return 1;

        // параллельная версия для 1..max_threads потоков
        for (int t = 1; t <= max_threads; t++) {
            if (!bench("reduction", run_par, n, t, reps, ref)) return 1;
        }
        std::cerr << "n=" << n << " готово" << std::endl;
    }
    return 0;
}

// Разбирает список размеров вида "1000,10000,1000000"
inline std::vector<std::size_t> parse_sizes(const char* s) {
    std::vector<std::size_t> sizes;
    char* end = nullptr;
    while (*s) {
        sizes.push_back(std::strtoull(s, &end, 10));
        if (end == s) break;  // не число: прекращаем разбор
        s = (*end == ',') ? end + 1 : end;
    }
    return sizes;
}
