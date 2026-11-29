#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "omp.h"

inline void check_same_size(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Длины векторов не совпадают. Скалярное произведение не может быть определено.");
    }
}

inline long long scalar_product_single_thread(const std::vector<int>& a, const std::vector<int>& b) {
    check_same_size(a, b);
    std::size_t length = a.size();
    long long result = 0;
    for (std::size_t i = 0; i < length; i++) {
        result += static_cast<long long>(a[i]) * b[i];
    }
    return result;
}

inline long long scalar_product_parallel_reduction(const std::vector<int>& a, const std::vector<int>& b) {
    check_same_size(a, b);
    std::size_t length = a.size();
    long long result = 0;
#pragma omp parallel for reduction(+ : result)
    for (std::size_t i = 0; i < length; i++) {
        result += static_cast<long long>(a[i]) * b[i];
    }
    return result;
}

inline long long scalar_product_parallel_atomic(const std::vector<int>& a, const std::vector<int>& b) {
    check_same_size(a, b);
    std::size_t length = a.size();
    long long result = 0;
#pragma omp parallel for
    for (std::size_t i = 0; i < length; i++) {
#pragma omp atomic update
        result += static_cast<long long>(a[i]) * b[i];
    }
    return result;
}

inline long long scalar_product_parallel_critical(const std::vector<int>& a, const std::vector<int>& b) {
    check_same_size(a, b);
    std::size_t length = a.size();
    long long result = 0;
#pragma omp parallel for
    for (std::size_t i = 0; i < length; i++) {
#pragma omp critical
        result += static_cast<long long>(a[i]) * b[i];
    }
    return result;
}

inline long long scalar_product_parallel_lock(const std::vector<int>& a, const std::vector<int>& b) {
    check_same_size(a, b);
    std::size_t length = a.size();
    long long result = 0;
    omp_lock_t lock;
    omp_init_lock(&lock);
#pragma omp parallel for
    for (std::size_t i = 0; i < length; i++) {
        omp_set_lock(&lock);
        result += static_cast<long long>(a[i]) * b[i];
        omp_unset_lock(&lock);
    }
    omp_destroy_lock(&lock);
    return result;
}