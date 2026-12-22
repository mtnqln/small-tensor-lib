#pragma once

#include <small-cuda-lib/mapped_file.hpp>
#include <small-cuda-lib/tensor.hpp>

namespace smallcudalib {
class SafeTensor {
    public:
        SafeTensor(smallcudalib::MappedFile& mappedfile);

        smallcudalib::TensorView get(const std::string& name);
        std::span<smallcudalib::TensorView> get_iter();
    private:
        std::vector<smallcudalib::TensorView> tensors;
        smallcudalib::MappedFile mappedfile;
        void build_tensors(const char* data_ptr);
};
};
