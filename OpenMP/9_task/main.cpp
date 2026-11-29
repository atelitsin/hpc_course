#include "benchmark.hpp"
#include "matrix_minmax.hpp"

#include <array>
#include <iomanip>
#include <string_view>

struct Teams {
    int outer;
    int inner;
};

constexpr std::array configurations{Teams{8, 1}, Teams{4, 2}, Teams{2, 4}, Teams{1, 8}};

template <bool CheckTeams = false>
int nested_max_of_mins(const int* matrix, std::size_t rows,
                       std::size_t columns, Teams teams, Teams* observed = nullptr) {
    check_matrix_correctness(matrix, rows, columns);
    int result = std::numeric_limits<int>::lowest();

#pragma omp parallel for num_threads(teams.outer) reduction(max : result)
    for (std::size_t i = 0; i < rows; ++i) {
        const int* row = matrix + i * columns;
        int row_min = std::numeric_limits<int>::max();
        if constexpr (CheckTeams) {
            observed[i].outer = omp_get_num_threads();
        }

#pragma omp parallel for num_threads(teams.inner) reduction(min : row_min)
        for (std::size_t j = 0; j < columns; ++j) {
            if constexpr (CheckTeams) {
                if (j == 0) {
                    observed[i].inner = omp_get_num_threads();
                }
            }
            row_min = std::min(row_min, row[j]);
        }
        result = std::max(result, row_min);
    }
    return result;
}

bool check_correctness() {
    constexpr std::array matrix{7, -9, 3, 6, 4, -2, -8, 9, 5};
    constexpr std::size_t rows = 3;
    constexpr std::size_t columns = 3;
    const int expected = find_max_of_mins_single_thread(matrix.data(), rows, columns);
    if (expected != -2 ||
        find_max_of_mins_multi_thread(matrix.data(), rows, columns) != expected) {
        std::cerr << "Ошибка проверки базовых версий\n";
        return false;
    }

    for (Teams teams : configurations) {
        std::array<Teams, rows> observed{};
        const int actual = nested_max_of_mins<true>(
            matrix.data(), rows, columns, teams, observed.data());
        for (Teams size : observed) {
            if (actual != expected || size.outer != teams.outer || size.inner != teams.inner) {
                std::cerr << "Запрошено " << teams.outer << 'x' << teams.inner
                          << ", получено " << size.outer << 'x' << size.inner
                          << ", результат " << actual << ", ожидалось " << expected << '\n';
                return false;
            }
        }
        std::cerr << teams.outer << 'x' << teams.inner << ": команды и результат проверены\n";
    }
    return true;
}

template <typename Run>
double median_seconds(Run run, int repetitions, int expected) {
    auto volatile invoke = +[](Run& operation) { return operation(); };
    if (invoke(run) != expected) {
        throw std::runtime_error("Ошибка проверки при прогреве");
    }
    std::vector<double> samples;
    samples.reserve(repetitions);
    constexpr double minimum_seconds = 0.002;
    std::size_t calls = 1;
    for (int rep = 0; rep < repetitions; ++rep) {
        for (;;) {
            const double start = omp_get_wtime();
            for (std::size_t call = 0; call < calls; ++call) {
                if (invoke(run) != expected) {
                    throw std::runtime_error("Ошибка проверки при замере");
                }
            }
            const double elapsed = omp_get_wtime() - start;
            if (elapsed >= minimum_seconds) {
                samples.push_back(elapsed / calls);
                break;
            }
            calls *= 2;
        }
    }
    std::sort(samples.begin(), samples.end());
    return (samples[(repetitions - 1) / 2] + samples[repetitions / 2]) / 2;
}

int main(int argc, char** argv) {
    omp_set_dynamic(0);
    omp_set_num_threads(8);
    omp_set_max_active_levels(2);
    if (!check_correctness()) {
        return 1;
    }
    if (argc == 1) {
        return 0;
    }
    const std::string_view mode = argv[1];
    if (argc != 2 || (mode != "--bench" && mode != "--bench-width")) {
        std::cerr << "Использование: task9 [--bench | --bench-width]\n";
        return 2;
    }

    constexpr int repetitions = 11;
    const bool width_sweep = mode == "--bench-width";
    const auto sizes = width_sweep
        ? std::vector<std::size_t>{3000, 16000, 64000, 128000, 256000, 512000,
                                   1000000, 2000000, 4000000, 8000000}
        : std::vector<std::size_t>{100, 300, 1000, 3000};
    std::cout << std::setprecision(12)
              << (width_sweep ? "variant,rows,columns" : "variant,n")
              << ",outer,inner,median_seconds,speedup\n";
    try {
        for (std::size_t columns : sizes) {
            const std::size_t rows = width_sweep ? 8 : columns;
            const auto matrix = generate_matrix(rows, columns, -1000, 1000, 1);
            const int expected = find_max_of_mins_single_thread(matrix.data(), rows, columns);
            const auto report = [&](const char* variant, Teams teams, double elapsed, double seq) {
                std::cout << variant << ',';
                if (width_sweep) {
                    std::cout << rows << ',';
                }
                std::cout << columns << ',' << teams.outer << ',' << teams.inner
                          << ',' << elapsed << ',' << seq / elapsed << '\n';
            };
            const double seq = median_seconds(
                [&] { return find_max_of_mins_single_thread(matrix.data(), rows, columns); },
                repetitions, expected);
            const double by_rows = median_seconds(
                [&] { return find_max_of_mins_multi_thread(matrix.data(), rows, columns); },
                repetitions, expected);
            report("seq", {1, 1}, seq, seq);
            report("rows", {8, 1}, by_rows, seq);
            for (Teams teams : configurations) {
                const double elapsed = median_seconds(
                    [&] { return nested_max_of_mins(matrix.data(), rows, columns, teams); },
                    repetitions, expected);
                report("nested", teams, elapsed, seq);
            }
            std::cout.flush();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
