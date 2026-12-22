#pragma once
#include <cstdint>
#include <vector>

template<typename T> std::vector<T> gemv(const std::vector<T>& W, const std::vector<T>& x, int M, int K);
template<typename T> std::vector<T> gemv_mt(const std::vector<T>& W, const std::vector<T>& x, int M, int K);

float bf16_to_fp32(std::array<std::byte,2> bf16);
float bf16_to_fp32(std::uint16_t bf16);
template<typename T> float to_float(T v);
