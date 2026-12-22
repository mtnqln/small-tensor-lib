#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <nlohmann/json.hpp>
#include <string>
#include <err.h>
#include <stdlib.h>
#include <sys/types.h>

#include <small-cuda-lib/safetensor.hpp>

namespace smallcudalib {

SafeTensor::SafeTensor(MappedFile& mappedfile) :tensors{},mappedfile{std::move(mappedfile)}
{
    build_tensors(this->mappedfile.get_ptr());
};

void SafeTensor::build_tensors(const char* data_ptr){

    const char* header_raw = data_ptr + 8;

    // read the first 8 bytes
    if (mappedfile.get_size() < 8)
        throw std::runtime_error("file too small");
    uint64_t header_size;
    std::memcpy(&header_size,data_ptr,8);

    // Checking that the header is not corrupted
    if (8+header_size>mappedfile.get_size()){
        throw std::runtime_error("Header likely corrupted as its indicated size doesn't match its actual size");
    };

    // parsing the header in json
    nlohmann::json header = nlohmann::json::parse(header_raw,header_raw + header_size);

    for (auto& element:header.items()){
        if (element.key()!="__metadata__"){
            TensorView tensor ;
            tensor.name = element.key();
            std::string raw_dtype = element.value().at("dtype").get<std::string>();
            tensor.dtype = convert_string_to_dtype(raw_dtype);
            tensor.shape = element.value().at("shape").get<std::vector<int>>();
            tensor.data_offsets = element.value().at("data_offsets").get<std::array<int64_t,2>>();
            auto [begin, end] = tensor.data_offsets;
            if (begin > end || 8 + header_size + end > mappedfile.get_size())
                throw std::runtime_error("bad offsets for " + tensor.name);
            tensor.data = std::span<const std::byte>(reinterpret_cast<const std::byte*>(data_ptr + 8 + header_size + tensor.data_offsets[0]),tensor.data_offsets[1] - tensor.data_offsets[0]);
            tensors.push_back(tensor);
        }
    }
};

std::span<TensorView> SafeTensor::get_iter(){
    return {this->tensors.begin(),this->tensors.end()};
}

TensorView SafeTensor::get(const std::string& name){
    for (const auto& x:this->tensors){
        if (x.name==name){
            return x;
        }
    }
    throw std::out_of_range("tensor not found: " + name);
}

}
