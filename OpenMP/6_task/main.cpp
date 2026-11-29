#include "benchmark.hpp"
#include <omp.h>

#include <string_view>

int run_benchmarks(int argc, char* argv[]);

int main(int argc, char* argv[]) {
    if (argc > 1 && std::string_view(argv[1]) == "--benchmark") {
        return run_benchmarks(argc - 2, argv + 2);
    }
    if (argc != 1) {
        std::cerr << "Использование: " << argv[0] << " [--benchmark [light_steps heavy_ratio heavy_percent]]\n";
        return 2;
    }

    const auto steps = make_workload(16);
    omp_set_dynamic(0);
    omp_set_num_threads(4);

    if (!check_run("sequential", run_sequential, steps)) return 1;

    omp_set_schedule(omp_sched_static, 4);
    if (!check_run("static,4", run_parallel, steps)) return 1;

    omp_set_schedule(omp_sched_dynamic, 1);
    if (!check_run("dynamic,1", run_parallel, steps)) return 1;

    omp_set_schedule(omp_sched_guided, 1);
    return check_run("guided,1", run_parallel, steps) ? 0 : 1;
}
