#include "small-cuda-lib/gem.hpp"
#include <bit>
#include <cstdint>
#include<sys/sysinfo.h>
#include <stdexcept>
#include <thread>
#include <vector>

float bf16_to_fp32(std::uint16_t bf16){
    return std::bit_cast<float>(static_cast<std::uint32_t>(bf16) << 16);
}

uint16_t fp32_to_bf16(float fp32){
    return static_cast<std::uint16_t>(std::bit_cast<uint32_t>(fp32) >> 16);
}

template<typename T>
float to_float(T v){
    if (std::is_same<T,uint16_t>::value){
        return bf16_to_fp32(v);
    } else {
        throw std::runtime_error("Invalid conversion to fp32");
    }
}

/// W matrix size MxK / x column vector (row-major data layout)
template<typename T> std::vector<T> gemv(const std::vector<T>& W, const std::vector<T>& x, int M, int K){
    int x_size = x.size();
    if (K!=x_size or W.size()!=M){
        throw std::runtime_error("Error of dimension for GEMV operation");
    }

    std::vector<T> result(M);

    for (int i=0;i!=M;i++){
        float accumulator = 0;
        for (int j=0;j!=K;j++){
            if (std::is_same<T,uint16_t>::value){
                accumulator += to_float(W[i*K+j])*to_float(x[j]);
            } else {
                accumulator += W[i*K+j]*x[j];
            }
        }
        if (std::is_same<T,uint16_t>::value){
            result[i] = fp32_to_bf16(accumulator);
        } else {
            result[i] = accumulator;
        }
    }
    return result;
};

template<typename T> std::vector<T> gemv_mt(const std::vector<T>& W, const std::vector<T>& x, int M, int K){

    int nthreads = std::thread::hardware_concurrency();

    int x_size = x.size();
    if (K!=x_size or W.size()!=M){
        throw std::runtime_error("Error of dimension for GEMV operation");
    }

    std::vector<T> result;

    int thread=0;
    std::vector<std::jthread> thread_vec;
    for (int i=0;i!=M;i++){
        std::vector<T> slice_W ;
        if(i<(int) (thread+1)*M/nthreads){
            slice_W.push_back(W[i]);
        }
        else{
            thread_vec.push_back(std::jthread{result.push_back(gemv(slice_W, x, slice_W.size(), K))});
            thread+=1;
        }
    }
    return result;

};


// Explicit instantiations — tells the compiler to generate these in gem.cpp.o
template std::vector<float> gemv<float>(
    const std::vector<float>&, const std::vector<float>&, int, int);

template std::vector<std::uint16_t> gemv<std::uint16_t>(
    const std::vector<std::uint16_t>&, const std::vector<std::uint16_t>&, int, int);
