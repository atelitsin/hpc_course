#pragma once

#include "workload.hpp"

#include <iostream>
#include <limits>

inline bool check_run(const char* name, auto run, const std::vector<int>& steps) {
    std::vector<double> out(steps.size(), std::numeric_limits<double>::quiet_NaN());
    run(steps, out);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const double expected = compute_item(i, steps[i]);
        if (out[i] != expected) {
            std::cerr << name << ": out[" << i << "] = " << out[i]
                      << ", ожидалось " << expected << '\n';
            return false;
        }
    }
    std::cout << name << ": OK\n";
    return true;
}
