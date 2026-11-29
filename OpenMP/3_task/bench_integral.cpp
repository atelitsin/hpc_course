#include <string>

#include "benchmark.hpp"

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Использование: ./task3_bench <cheap|heavy> [n1,n2,...] [reps] "
                     "[max_threads]\n";
        return 2;
    }
    const std::string which = argv[1];
    std::vector<std::size_t> sizes =
        (argc > 2) ? parse_sizes(argv[2])
                   : std::vector<std::size_t>{1'000, 10'000, 100'000, 1'000'000, 10'000'000, 100'000'000};
    const int reps = (argc > 3) ? std::atoi(argv[3]) : 10;
    const int max_threads = (argc > 4) ? std::atoi(argv[4]) : omp_get_max_threads();

    if ((which != "cheap" && which != "heavy") || sizes.empty() || reps < 1 || max_threads < 1) {
        std::cerr << "Использование: ./task3_bench <cheap|heavy> [n1,n2,...] [reps] "
                     "[max_threads]\n";
        return 2;
    }
    for (std::size_t n : sizes) {
        if (n == 0) {
            std::cerr << "Размер n должен быть положительным.\n";
            return 2;
        }
    }

    std::cerr << which << ": reps=" << reps << ", max_threads=" << max_threads << ", размеров: " << sizes.size()
              << std::endl;

    omp_set_dynamic(0);
    std::cout.precision(12);
    std::cout << std::fixed;
    std::cout << "variant,n,threads,rep,seconds,calls\n";

    if (which == "cheap") {
        return run_benchmark([](double x) { return f(x); }, kCheap, sizes, reps, max_threads);
    }
    return run_benchmark([](double x) { return heavy(x); }, kHeavy, sizes, reps, max_threads);
}
