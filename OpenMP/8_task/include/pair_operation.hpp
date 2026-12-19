#pragma once

#include "../../2_task/include/scalar_product.hpp"

#include <cmath>
#include <ostream>

inline void write_pair_result(std::ostream& output, const std::vector<int>& first,
                              const std::vector<int>& second, int exp_terms) {
    if (exp_terms == 0) {
        output << scalar_product_single_thread(first, second) << '\n';
        return;
    }

    double sum = 0.0;
    const double step = 1.0 / exp_terms;
    for (std::size_t i = 0; i < first.size(); ++i) {
        const double difference = (static_cast<double>(first[i]) - second[i]) / 100.0;
        for (int k = 0; k < exp_terms; ++k) {
            const double x = difference + k * step;
            sum += std::exp(-x * x);
        }
    }
    output << sum << '\n';
}
