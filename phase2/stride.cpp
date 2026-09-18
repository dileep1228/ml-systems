#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace std;

double median(vector<double>& values) {
    sort(values.begin(), values.end());

    size_t n = values.size();

    if (n % 2 == 1) {
        return values[n / 2];
    }

    return (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

int main() {
    vector<size_t> sizes = {
        8ULL * 1024,
        32ULL * 1024,
        64ULL * 1024,
        128ULL * 1024,
        256ULL * 1024,
        512ULL * 1024,
        1ULL * 1024 * 1024,
        2ULL * 1024 * 1024,
        4ULL * 1024 * 1024,
        8ULL * 1024 * 1024,
        16ULL * 1024 * 1024,
        32ULL * 1024 * 1024,
        // 64ULL * 1024 * 1024,
        // 128ULL * 1024 * 1024,
        // 256ULL * 1024 * 1024
    };

    random_device rd;
    mt19937 gen(47);

    const int runs = 10;

    for (size_t bytes : sizes) {
        size_t N = bytes / sizeof(size_t);

        vector<size_t> order(N);
        vector<size_t> next(N);

        // order = [0, 1, 2, 3, ...]
        for (size_t i = 0; i < N; i++) {
            order[i] = i;
        }

        // Randomize the order
        shuffle(order.begin(), order.end(), gen);

        // Build one random cycle:
        //
        // order[0] -> order[1] -> order[2] -> ... -> order[N-1]
        //      ^                                            |
        //      |____________________________________________|
        //
        for (size_t i = 0; i < N - 1; i++) {
            next[order[i]] = order[i + 1];
        }

        next[order[N - 1]] = order[0];

        // -------------------------
        // Warmup
        // -------------------------
        size_t index = order[0];

        for (size_t i = 0; i < N; i++) {
            index = next[index];
        }

        // Make result observable
        if (index == N + 1) {
            printf("impossible\n");
        }

        // -------------------------
        // Benchmark
        // -------------------------
        vector<double> measurements;

        for (int run = 0; run < runs; run++) {
            index = order[0];

            auto start = chrono::steady_clock::now();

            for (size_t i = 0; i < N; i++) {
                index = next[index];
            }

            auto end = chrono::steady_clock::now();

            double ns =
                chrono::duration<double, nano>(
                    end - start
                ).count();

            double ns_per_access = ns / N;

            measurements.push_back(ns_per_access);

            // Make sure compiler cannot throw away the traversal
            if (index == N + 1) {
                printf("impossible\n");
            }
        }

        double med = median(measurements);

        printf(
            "size %10zu bytes | %8.2f KB | %7.2f MB | "
            "elements %9zu | median %8.2f ns/access\n",
            bytes,
            bytes / 1024.0,
            bytes / (1024.0 * 1024.0),
            N,
            med
        );
    }

    return 0;
}