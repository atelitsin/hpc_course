#include "include/sections.hpp"

#include <omp.h>

#include <atomic>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "include/pair_operation.hpp"
#include "include/read_pair.hpp"

void run_sections(std::istream& input, std::ostream& output, int exp_terms) {
    std::vector<int> vec1;
    std::vector<int> vec2;

    std::atomic<int> vectors_read = 0;
    std::atomic<int> vectors_processed = 0;
    std::atomic<bool> reading_is_done = false;
    std::exception_ptr read_error;
    bool has_two_threads = false;

#pragma omp parallel num_threads(2)
    {
#pragma omp single
        {
            has_two_threads = omp_get_num_threads() == 2;
        }

        if (has_two_threads) {
#pragma omp sections
            {
#pragma omp section
                {
                    std::vector<int> next_vec1;
                    std::vector<int> next_vec2;
                    try {
                        while (read_pair(input, next_vec1, next_vec2)) {
                            while (vectors_processed.load() != vectors_read.load()) {
                            }
                            vec1.swap(next_vec1);
                            vec2.swap(next_vec2);
                            ++vectors_read;
                        }
                    } catch (...) {
                        read_error = std::current_exception();
                    }
                    reading_is_done.store(true);
                }
#pragma omp section
                {
                    while (true) {
                        const bool done = reading_is_done.load();
                        if (vectors_processed.load() == vectors_read.load()) {
                            if (done) {
                                break;
                            }
                            continue;
                        }

                        write_pair_result(output, vec1, vec2, exp_terms);
                        ++vectors_processed;
                    }
                }
            }
        }
    }

    if (!has_two_threads) {
        throw std::runtime_error("Для OpenMP sections нужны два потока");
    }
    if (read_error) {
        std::rethrow_exception(read_error);
    }
}
