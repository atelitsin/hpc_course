#pragma once

#include <chrono>
#include <iostream>

using ProfileClock = std::chrono::steady_clock;

inline double profile_elapsed(ProfileClock::time_point start) {
    return std::chrono::duration<double>(ProfileClock::now() - start).count();
}

struct ConsumerProfile {
    double wait_seconds = 0;
    double compute_seconds = 0;

    void print(double total_seconds) const {
        std::cerr << wait_seconds << ',' << compute_seconds << ',' << total_seconds << '\n';
    }
};
