#include "benchmark.hpp"
#include <omp.h>

int main() {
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
