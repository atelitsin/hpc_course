#include "integral.hpp"

#include <iostream>

int main() {
    std::cout << integrate_single_thread(f, 0, 5, 10000) << std::endl;

    std::cout << integrate_multi_thread(f, 0, 5, 10000);
}
