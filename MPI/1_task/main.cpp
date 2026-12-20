#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static int parse_nonnegative(const std::string& argument) {
    try {
        std::size_t parsed = 0;
        const int value = std::stoi(argument, &parsed);
        if (parsed == argument.size() && value >= 0) {
            return value;
        }
    } catch (const std::logic_error&) {
        return -1;
    }
    return -1;
}

static double find_max(const std::vector<int>& values, int length, int exp_terms) {
    if (exp_terms == 0) {
        return values.empty() ? std::numeric_limits<int>::min() : *std::max_element(values.begin(), values.end());
    }

    double best = -std::numeric_limits<double>::infinity();
    const double scale = 1.0 / length;
    const double shift_step = 0.5 / exp_terms;
    for (const int value : values) {
        const double x = value * scale + 0.5;
        double score = 0.0;
        for (int k = 0; k < exp_terms; ++k) {
            const double shifted = x + k * shift_step;
            score += std::exp(-shifted * shifted);
        }
        best = std::max(best, score);
    }
    return best;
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

    const int length = argc > 1 ? parse_nonnegative(argv[1]) : 6;
    const int exp_terms = argc > 2 ? parse_nonnegative(argv[2]) : 0;
    if (argc > 3 || length <= 0 || exp_terms < 0) {
        if (rank == 0) {
            std::cerr << "Usage: task1 [positive vector size [exp calls per element]]\n";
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

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    int local_count = 0;
    MPI_Scatter(counts.data(), 1, MPI_INT, &local_count, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> local(local_count);
    MPI_Scatterv(values.data(), counts.data(), displacements.data(), MPI_INT, local.data(), local_count, MPI_INT, 0,
                 MPI_COMM_WORLD);

    const double local_max = find_max(local, length, exp_terms);
    double global_max = 0.0;
    if (exp_terms == 0) {
        const int local_int_max = static_cast<int>(local_max);
        int global_int_max = 0;
        MPI_Reduce(&local_int_max, &global_int_max, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
        global_max = global_int_max;
    } else {
        MPI_Reduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    const double elapsed = MPI_Wtime() - start;
    double max_elapsed = 0.0;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int exit_code = 0;
    if (rank == 0) {
        const double seq_start = MPI_Wtime();
        const double seq_max = find_max(values, length, exp_terms);
        const double seq_elapsed = MPI_Wtime() - seq_start;

        std::cout << "Global max: " << global_max << '\n';
        std::cout << "Sequential time: " << seq_elapsed << " s\n";
        std::cout << "MPI time: " << max_elapsed << " s\n";
        if (max_elapsed > 0.0) {
            std::cout << "Speedup: " << seq_elapsed / max_elapsed << "x\n";
        }
        if (seq_max != global_max) {
            std::cerr << "Sequential maximum differs from MPI maximum\n";
            exit_code = 1;
        }
    }

    char node[MPI_MAX_PROCESSOR_NAME];
    int node_length;
    MPI_Get_processor_name(node, &node_length);
    std::cout << "Rank " << rank << " on " << node << ": " << local_count << " elements";
    if (!local.empty()) {
        std::cout << ", local max " << local_max;
    }
    std::cout << '\n';

    MPI_Finalize();
    return exit_code;
}
