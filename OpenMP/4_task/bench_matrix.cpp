#include "benchmark.hpp"
#include "matrix_minmax.hpp"

int main(int argc, char *argv[]) {
    std::vector<std::size_t> sizes = (argc > 1)
                                         ? parse_sizes(argv[1])
                                         : std::vector<std::size_t>{100, 300, 1000, 3000, 10000};
    const int reps = (argc > 2) ? std::atoi(argv[2]) : 10;
    const int max_threads = (argc > 3) ? std::atoi(argv[3]) : omp_get_max_threads();

    if (sizes.empty() || reps < 1 || max_threads < 1) {
        std::cerr << "Использование: ./bench_matrix [N1,N2,...] [reps] [max_threads]\n";
        return 2;
    }
    if (std::find(sizes.begin(), sizes.end(), std::size_t{0}) != sizes.end()) {
        std::cerr << "Размер матрицы N должен быть положительным.\n";
        return 2;
    }

    std::cerr << "reps=" << reps << ", max_threads=" << max_threads
              << ", размеров: " << sizes.size() << std::endl;

    omp_set_dynamic(0);
    std::cout.precision(12);
    std::cout << std::fixed;
    std::cout << "variant,n,threads,rep,seconds,calls\n";

    try {
        for (std::size_t n : sizes) {
            const std::vector<int> matrix = generate_matrix(n, n, -1000, 1000, 1);
            const int ref = reference_max_of_mins(matrix.data(), n, n);

            auto run_seq = [&]() { return find_max_of_mins_single_thread(matrix.data(), n, n); };
            auto run_par = [&]() { return find_max_of_mins_multi_thread(matrix.data(), n, n); };

            if (!bench("seq", run_seq, n, 1, reps, ref)) return 1;

            for (int t = 1; t <= max_threads; t++) {
                if (!bench("reduction", run_par, n, t, reps, ref)) return 1;
            }
            std::cerr << "N=" << n << " готово" << std::endl;
        }
    } catch (const std::exception &e) {
        std::cerr << "Исключение: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
