#pragma once

#include <chrono>
#include <iostream>

using ProfileClock = std::chrono::steady_clock;

inline double profile_elapsed(ProfileClock::time_point start) {
    return std::chrono::duration<double>(ProfileClock::now() - start).count();
}

struct SectionsProfile {
    double read_seconds = 0;
    double reader_wait_seconds = 0;
    double reader_total_seconds = 0;
    double consumer_wait_seconds = 0;
    double compute_seconds = 0;
    double consumer_total_seconds = 0;

    void print() const {
        std::cerr << read_seconds << ',' << reader_wait_seconds << ',' << reader_total_seconds
                  << ',' << consumer_wait_seconds << ',' << compute_seconds
                  << ',' << consumer_total_seconds << '\n';
    }
};
