#include "../2_task/include/scalar_product.hpp"
#include "include/read_pair.hpp"
#include "include/sections.hpp"

#include <exception>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

static void run_sequential(std::istream& input, std::ostream& output) {
    std::vector<int> a, b;
    while (read_pair(input, a, b)) {
        output << scalar_product_single_thread(a, b) << '\n';
    }
}

int main(int argc, char* argv[]) {
    const bool parallel = argc > 1 && std::string_view(argv[1]) == "--sections";
    const int path_arg = parallel ? 2 : 1;
    if (argc > path_arg + 1) {
        std::cerr << "Использование: task8 [--sections] [файл]\n";
        return 1;
    }
    const char* path = argc > path_arg ? argv[path_arg] : "vectors.txt";
    std::ifstream input(path);
    if (!input) {
        std::cerr << "Не удалось открыть файл " << path << '\n';
        return 1;
    }

    try {
        if (parallel) {
            run_sections(input, std::cout);
        } else {
            run_sequential(input, std::cout);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
