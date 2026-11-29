#pragma once

#include <istream>
#include <stdexcept>
#include <vector>

inline bool read_pair(std::istream& input, std::vector<int>& a, std::vector<int>& b) {
    input >> std::ws;
    if (input.eof() && !input.bad()) {
        return false;
    }

    int n;
    if (!(input >> n) || n < 0) {
        throw std::runtime_error("Не удалось прочитать корректную длину векторов");
    }

    a.resize(n);
    b.resize(n);
    for (int& value : a) {
        if (!(input >> value)) {
            throw std::runtime_error("Не удалось прочитать первый вектор");
        }
    }

    for (int& value : b) {
        if (!(input >> value)) {
            throw std::runtime_error("Не удалось прочитать второй вектор");
        }
    }

    return true;
}
