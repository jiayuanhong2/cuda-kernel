#include <iostream>
#include <chrono>
#include <string>
#include <algorithm>
#include <cmath>
#include <benchmark/benchmark.h>
#include <vector>
#include <numeric>

void print(const std::string& s) {
    std::cout << s << '\n';
}

template<class T> inline void no_opt(T& v) {
    asm volatile("" : "+r"(v) : : "memory");
}


int main() {
    int a = 10, b = 20, c = 0;
    constexpr int N = 100'000'000;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < N; i++) {
        no_opt(a);
        c = std::pow(a, b);
        no_opt(c);
    }
    auto end = std::chrono::steady_clock::now();
    std::cout << std::chrono::duration<double, std::nano>(end - start).count() / N << " ns/iter\n";
}