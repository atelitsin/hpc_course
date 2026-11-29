#include "include/sections.hpp"

#include <condition_variable>
#include <exception>
#include <iostream>
#include <mutex>
#include <utility>
#include <vector>

#include "../2_task/include/scalar_product.hpp"
#include "include/read_pair.hpp"

#include <omp.h>

#ifdef TASK8_PROFILE
#include "include/consumer_profile.hpp"
#endif

struct PairBuffer {
    std::vector<int> first;
    std::vector<int> second;
    std::mutex mutex;
    std::condition_variable cv;
    bool ready = false;
    bool done = false;
#ifdef TASK8_PROFILE
    ConsumerProfile profile;
#endif
};

void publish_pair(PairBuffer& pb, std::vector<int> v1, std::vector<int> v2) {
    std::unique_lock<std::mutex> lock(pb.mutex);
    pb.cv.wait(lock, [&] { return !pb.ready; });

    pb.first = std::move(v1);
    pb.second = std::move(v2);
    pb.ready = true;

    lock.unlock();
    pb.cv.notify_one();
}

bool take_pair(PairBuffer& pb, std::vector<int>& v1, std::vector<int>& v2) {
    std::unique_lock<std::mutex> lock(pb.mutex);
#ifdef TASK8_PROFILE
    const auto wait_start = ProfileClock::now();
#endif
    pb.cv.wait(lock, [&] { return pb.ready || pb.done; });
#ifdef TASK8_PROFILE
    pb.profile.wait_seconds += profile_elapsed(wait_start);
#endif

    if (!pb.ready) {
        return false;
    }
    v1 = std::move(pb.first);
    v2 = std::move(pb.second);
    pb.ready = false;
    lock.unlock();
    pb.cv.notify_one();
    return true;
}

void finish_reading(PairBuffer& pb) {
    {
        std::lock_guard<std::mutex> lock(pb.mutex);
        pb.done = true;
    }
    pb.cv.notify_one();
}

std::exception_ptr read_pairs(std::istream& input, PairBuffer& pb) {
    std::exception_ptr error;
    try {
        std::vector<int> first, second;
        while (read_pair(input, first, second)) {
            publish_pair(pb, std::move(first), std::move(second));
        }
    } catch (...) {
        error = std::current_exception();
    }

    finish_reading(pb);
    return error;
}

void process_pair(std::ostream& output, PairBuffer& pb) {
    std::vector<int> first, second;
#ifdef TASK8_PROFILE
    const auto loop_start = ProfileClock::now();
#endif
    while (take_pair(pb, first, second)) {
#ifdef TASK8_PROFILE
        const auto compute_start = ProfileClock::now();
#endif
        const auto result = scalar_product_single_thread(first, second);
#ifdef TASK8_PROFILE
        pb.profile.compute_seconds += profile_elapsed(compute_start);
#endif
        output << result << '\n';
    }
#ifdef TASK8_PROFILE
    pb.profile.print(profile_elapsed(loop_start));
#endif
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
                { process_pair(output, pb); }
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
