#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <array>
#include <vector>
namespace smallcudalib {

enum class Dtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    BOOL
};

struct TensorView {
    std::string name;
    Dtype dtype;
    std::vector<int> shape;
    std::array<int64_t,2> data_offsets;
    std::span<const std::byte> data;
};

Dtype convert_string_to_dtype(const std::string& raw_dtype);

constexpr std::size_t dtype_size(Dtype dtype) {
    switch (dtype) {
        case Dtype::F64:  return 8;
        case Dtype::I64:  return 8;
        case Dtype::F32:  return 4;
        case Dtype::I32:  return 4;
        case Dtype::F16:  return 2;
        case Dtype::BF16: return 2;
        case Dtype::I16:  return 2;
        case Dtype::I8:   return 1;
        case Dtype::U8:   return 1;
        case Dtype::BOOL: return 1;
    }
    throw std::invalid_argument("Unknown Dtype");
}

constexpr std::string to_string(Dtype dtype) noexcept {
    switch (dtype) {
        case Dtype::F64:  return "F64";
        case Dtype::F32:  return "F32";
        case Dtype::F16:  return "F16";
        case Dtype::BF16: return "BF16";
        case Dtype::I64:  return "I64";
        case Dtype::I32:  return "I32";
        case Dtype::I16:  return "I16";
        case Dtype::I8:   return "I8";
        case Dtype::U8:   return "U8";
        case Dtype::BOOL: return "BOOL";
    }
    return "UNKNOWN";
}

inline std::ostream& operator<<(std::ostream& os, Dtype dtype) {
    return os << to_string(dtype);
}

std::vector<float> to_float_vector(const TensorView& t);
std::vector<uint16_t> to_bf16_vector(const TensorView& t);

};
