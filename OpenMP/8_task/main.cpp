#include "include/pair_operation.hpp"
#include "include/read_pair.hpp"
#include "include/sections.hpp"

#include <charconv>
#include <exception>
#include <fstream>
#include <iostream>
#include <string_view>
#include <vector>

static void run_sequential(std::istream& input, std::ostream& output, int exp_terms) {
    std::vector<int> a, b;
    while (read_pair(input, a, b)) {
        write_pair_result(output, a, b, exp_terms);
    }
}

int main(int argc, char* argv[]) {
    const bool parallel = argc > 1 && std::string_view(argv[1]) == "--sections";
    int path_arg = parallel ? 2 : 1;
    int exp_terms = 0;
    if (path_arg < argc && std::string_view(argv[path_arg]) == "--exp") {
        ++path_arg;
        const std::string_view count = path_arg < argc ? argv[path_arg] : "";
        const auto end = count.data() + count.size();
        const auto [parsed, error] = std::from_chars(count.data(), end, exp_terms);
        if (error != std::errc{} || parsed != end || exp_terms < 1) {
            std::cerr << "После --exp укажите положительное число вычислений на элемент\n";
            return 1;
        }
        ++path_arg;
    }
    if (argc > path_arg + 1) {
        std::cerr << "Использование: task8 [--sections] [--exp N] [файл]\n";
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
            run_sections(input, std::cout, exp_terms);
        } else {
            run_sequential(input, std::cout, exp_terms);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
