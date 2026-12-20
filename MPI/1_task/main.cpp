#include <mpi.h>

#include <algorithm>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static int parse_length(int argc, char** argv) {
    if (argc == 1) {
        return 6;
    }
    if (argc != 2) {
        return 0;
    }

    try {
        const std::string argument = argv[1];
        std::size_t parsed = 0;
        const int length = std::stoi(argument, &parsed);
        if (parsed == argument.size() && length > 0) {
            return length;
        }
    } catch (const std::logic_error&) {
        return 0;
    }
    return 0;
}

std::vector<int> make_counts(const int length, const int size) {
    std::vector<int> result(size, length / size);
    const int counts_left = length % size;
    for (int i = 0; i < counts_left; ++i) {
        result[i]++;
    }
    return result;
}

std::vector<int> make_displacements(const std::vector<int>& counts) {
    const int size = counts.size();
    std::vector<int> result(size);
    for (int i = 1; i < size; ++i) {
        result[i] = counts[i - 1] + result[i - 1];
    }
    return result;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int length = parse_length(argc, argv);
    if (length == 0) {
        if (rank == 0) {
            std::cerr << "Usage: task1 [positive vector size]\n";
        }
        MPI_Finalize();
        return 1;
    }

    std::vector<int> values;
    std::vector<int> counts;
    std::vector<int> displacements;
    if (rank == 0) {
        values.resize(length);
        std::iota(values.begin(), values.end(), -length);
        counts = make_counts(length, size);
        displacements = make_displacements(counts);
    }

    int local_count = 0;
    MPI_Scatter(counts.data(), 1, MPI_INT, &local_count, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> local(local_count);
    MPI_Scatterv(values.data(), counts.data(), displacements.data(), MPI_INT, local.data(), local_count, MPI_INT, 0,
                 MPI_COMM_WORLD);

    const int local_max =
        local.empty() ? std::numeric_limits<int>::min() : *std::max_element(local.begin(), local.end());
    int global_max = std::numeric_limits<int>::min();
    MPI_Reduce(&local_max, &global_max, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << global_max << '\n';
    }
    if (!local.empty()) {
        std::cout << "Rank: " << rank << " Local max: " << local_max << "\n";
    }

    MPI_Finalize();
    return 0;
}
