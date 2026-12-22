#include <cstdint>
#include <cstring>
#include <small-cuda-lib/tensor.hpp>
#include <stdexcept>
#include <vector>

namespace smallcudalib{

/// Might throw std::invalid_argument
Dtype convert_string_to_dtype(const std::string& raw_dtype){
    if (raw_dtype=="F64") {
        return Dtype::F64;
    } else if (raw_dtype=="F32") {
        return Dtype::F32;
    } else if (raw_dtype=="F16") {
        return Dtype::F16;
    } else if (raw_dtype=="BF16") {
        return Dtype::BF16;
    } else if (raw_dtype=="I64") {
        return Dtype::I64;
    } else if (raw_dtype=="I32") {
        return Dtype::I32;
    } else if (raw_dtype=="I16") {
        return Dtype::I16;
    } else if (raw_dtype=="I8") {
        return Dtype::I8;
    } else if (raw_dtype=="U8") {
        return Dtype::U8;
    } else if (raw_dtype=="BOOL") {
        return Dtype::BOOL;
    } else {
        throw std::invalid_argument("Unknown dtype: " + raw_dtype);
    }
};

std::vector<float> to_float_vector(const TensorView& t){

    if (t.dtype != Dtype::F32) throw std::invalid_argument("to_float_vector: tensor " + t.name + " is not F32");

    std::vector<float> out(t.data.size() / 4);
    std::memcpy(out.data(), t.data.data(), t.data.size());
    return out;
}

std::vector<uint16_t> to_bf16_vector(const TensorView& t){

    if (t.dtype != Dtype::BF16) throw std::invalid_argument("to_bf16_vector: tensor " + t.name + " is not BF16");

    std::vector<uint16_t> out(t.data.size() / 2);
    std::memcpy(out.data(), t.data.data(), t.data.size());
    return out;
}

};
