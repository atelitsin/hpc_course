#include "include/sections.hpp"

#include <atomic>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../2_task/include/scalar_product.hpp"
#include "include/read_pair.hpp"

#include <omp.h>

struct PairBuffer {
    std::vector<int> first;
    std::vector<int> second;
    std::atomic<std::size_t> pairs_read{0};
    std::atomic<std::size_t> pairs_processed{0};
    std::atomic<bool> reading_done{false};
};

std::exception_ptr read_pairs(std::istream& input, PairBuffer& pb) {
    std::exception_ptr error;
    try {
        std::vector<int> first, second;
        std::size_t read_count = 0;
        for (;;) {
            const bool ready = read_pair(input, first, second);
            if (!ready) {
                break;
            }
            while (pb.pairs_processed.load() != read_count) {
            }
            pb.first.swap(first);
            pb.second.swap(second);
            pb.pairs_read.store(++read_count);
        }
    } catch (...) {
        error = std::current_exception();
    }

    pb.reading_done.store(true);
    return error;
}

void process_pairs(std::ostream& output, PairBuffer& pb) {
    std::size_t processed_count = 0;
    while (true) {
        bool done;
        bool pair_available;
        do {
            // Check completion first so the final publication is visible before exit.
            done = pb.reading_done.load();
            pair_available = pb.pairs_read.load() != processed_count;
        } while (!pair_available && !done);
        if (!pair_available) {
            break;
        }

        const auto result = scalar_product_single_thread(pb.first, pb.second);
        output << result << '\n';
        pb.pairs_processed.store(++processed_count);
    }
}

void run_sections(std::istream& input, std::ostream& output) {
    PairBuffer pb;
    std::exception_ptr error;
    int team_size = 0;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        { team_size = omp_get_num_threads(); }

        if (team_size == 2) {
#pragma omp sections
            {
#pragma omp section
                { error = read_pairs(input, pb); }
#pragma omp section
                { process_pairs(output, pb); }
            }
        }
    }
    if (team_size != 2) {
        throw std::runtime_error("Для OpenMP sections нужны два потока");
    }
    if (error) {
        std::rethrow_exception(error);
    }
}
