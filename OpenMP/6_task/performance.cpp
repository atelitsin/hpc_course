#include "workload.hpp"

#include <algorithm>
#include <charconv>
#include <string_view>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

#include <omp.h>

struct Configuration {
    const char* name;
    omp_sched_t schedule;
    int threads;
    int chunk;
};

struct Profile {
    const char* name;
    int light_steps;
    int heavy_steps;
    unsigned heavy_percent;
};

bool benchmark_workload(const Profile& profile, std::size_t n) {
    const auto steps = make_workload(n, profile.light_steps, profile.heavy_steps,
                                     profile.heavy_percent);
    std::vector<double> expected(steps.size());
    for (std::size_t i = 0; i < steps.size(); ++i) {
        expected[i] = compute_item(i, steps[i]);
    }
    std::vector<double> out(steps.size());

    std::vector<Configuration> configurations{{"seq", omp_sched_static, 1, 0}};
    for (int threads : {1, 2, 4, 8, 16}) {
        const auto block = static_cast<int>(steps.size() / threads);
        configurations.push_back({"static_block", omp_sched_static, threads, block});
        for (int chunk : {1, 64}) {
            configurations.push_back({"static", omp_sched_static, threads, chunk});
            configurations.push_back({"dynamic", omp_sched_dynamic, threads, chunk});
            configurations.push_back({"guided", omp_sched_guided, threads, chunk});
        }
    }

    std::mt19937 order(42);
    for (int rep = 0; rep <= 11; ++rep) {
        std::shuffle(configurations.begin(), configurations.end(), order);
        for (const auto& config : configurations) {
            omp_set_num_threads(config.threads);
            omp_set_schedule(config.schedule, config.chunk);
            const auto run = config.chunk == 0 ? run_sequential : run_parallel;
            std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
            const double start = omp_get_wtime();
            run(steps, out);
            const double elapsed = omp_get_wtime() - start;
            if (out != expected) {
                std::cerr << "Ошибка проверки " << profile.name << ',' << steps.size()
                          << ',' << config.name << ',' << config.threads
                          << ',' << config.chunk << '\n';
                return false;
            }
            if (rep > 0) {
                std::cout << profile.name << ',' << steps.size() << ',' << config.name << ','
                          << config.threads << ',' << config.chunk << ',' << rep
                          << ',' << elapsed << ',' << profile.light_steps << ','
                          << profile.heavy_steps << ',' << profile.heavy_percent << '\n';
            }
        }
    }
    return true;
}

bool parse_number(std::string_view input, auto& value) {
    const auto end = input.data() + input.size();
    const auto [ptr, error] = std::from_chars(input.data(), end, value);
    return error == std::errc{} && ptr == end;
}

int run_benchmarks(int argc, char* argv[]) {
    std::vector<Profile> profiles{
        {"uniform", 120, 120, 25},
        {"mild", 96, 192, 25},
        {"moderate", 80, 240, 25},
        {"uneven", 60, 300, 25},
    };
    if (argc != 0) {
        Profile custom{"custom", 0, 0, 0};
        double ratio = 0;
        if (argc != 3 || !parse_number(argv[0], custom.light_steps) ||
            !parse_number(argv[1], ratio) || !parse_number(argv[2], custom.heavy_percent) ||
            custom.light_steps < 1 || !std::isfinite(ratio) || ratio < 1 ||
            custom.heavy_percent > 100) {
            std::cerr << "Ожидаются light_steps >= 1, heavy_ratio >= 1 и heavy_percent от 0 до 100.\n";
            return 2;
        }
        const double heavy_steps = std::round(custom.light_steps * ratio);
        if (heavy_steps > std::numeric_limits<int>::max()) {
            std::cerr << "Число шагов тяжёлой итерации превышает диапазон int.\n";
            return 2;
        }
        custom.heavy_steps = static_cast<int>(heavy_steps);
        profiles = {custom};
    }

    omp_set_dynamic(0);
    std::cout << "workload,n,schedule,threads,chunk,rep,seconds,light_steps,heavy_steps,heavy_percent\n"
              << std::setprecision(12);
    for (std::size_t n : {10000, 50000, 100000}) {
        for (const auto& profile : profiles) {
            if (!benchmark_workload(profile, n)) return 1;
        }
    }
    if (argc == 0) {
        // Суммарная нагрузка меняется, отношение 4 и доля 25% фиксированы.
        const Profile load_sweep[] = {
            {"load_50", 50, 200, 25},
            {"load_100", 100, 400, 25},
            {"load_200", 200, 800, 25},
            {"load_300", 300, 1200, 25},
            {"load_400", 400, 1600, 25},
            {"load_500", 500, 2000, 25},
        };
        // Отношение 2 и средние 165 шагов фиксированы, меняется доля.
        const Profile share_sweep[] = {
            {"share_0", 165, 330, 0},
            {"share_10", 150, 300, 10},
            {"share_25", 132, 264, 25},
            {"share_50", 110, 220, 50},
        };
        constexpr std::size_t sweep_size = 10000;
        for (const auto& profile : load_sweep) {
            if (!benchmark_workload(profile, sweep_size)) return 1;
        }
        for (const auto& profile : share_sweep) {
            if (!benchmark_workload(profile, sweep_size)) return 1;
        }
    }
    return 0;
}
