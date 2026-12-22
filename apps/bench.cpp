#include "small-cuda-lib/gem.hpp"
#include "small-cuda-lib/tensor.hpp"
#include <cstdint>
#include <iostream>
#include <small-cuda-lib/lib.hpp>
#include <stdexcept>
#include <chrono>
#include <sys/types.h>

template <typename T>
void bench(const std::vector<T>& W, const std::vector<T>& x, int M, int K) {
    int warmup = 3;
    int size_bench = 20;
    for (int i = 0; i < warmup; i++) gemv(W, x, M, K);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < size_bench; i++) gemv(W, x, M, K);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / size_bench;
    double gbs = (double)(M*K + K + K )* sizeof(T) / (ms * 1e6); // read in memory W and x write in memory y
    std::cout << ms << " ms, " << gbs << " GB/s\n";
}

int main(int argc,char* argv[]){

    if (argc<2){throw std::runtime_error("Not enough arguments to run benchmark");}

    smallcudalib::MappedFile mapped_file(argv[1]);
    smallcudalib::SafeTensor safetensor_qwen(mapped_file);
    smallcudalib::TensorView tensor_raw = safetensor_qwen.get(argv[2]);

    smallcudalib::MappedFile mapped_file_x("tests/data/gemv.safetensors");
    smallcudalib::SafeTensor safetensor_x(mapped_file_x);
    const smallcudalib::TensorView x_raw = safetensor_x.get("x");

    smallcudalib::Dtype dtype = tensor_raw.dtype;
    if (dtype==smallcudalib::Dtype::BF16){
        const std::vector<uint16_t> x = smallcudalib::to_bf16_vector(x_raw);
        const std::vector<uint16_t> tensor = smallcudalib::to_bf16_vector(tensor_raw);
        bench<uint16_t>(tensor, x, tensor_raw.shape[0], tensor_raw.shape[1]);
    }
    else if (dtype==smallcudalib::Dtype::F32){
        const std::vector<float> x = smallcudalib::to_float_vector(x_raw);
        const std::vector<float> tensor = smallcudalib::to_float_vector(tensor_raw);
        bench<float>(tensor, x, tensor_raw.shape[0], tensor_raw.shape[1]);
    }
    else {
        throw std::runtime_error("Format not implemented" + smallcudalib::to_string(dtype));
    }
}
