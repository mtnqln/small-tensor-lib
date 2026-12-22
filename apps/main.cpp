#include <cstdint>
#include <iostream>
#include <small-cuda-lib/lib.hpp>

float max_rel_error(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    float m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float x = bf16_to_fp32(a[i]), y = bf16_to_fp32(b[i]);
        m = std::max(m, std::abs(x - y) / std::max(std::abs(y), 1e-6f)); }
    return m; }


int main(int argc,char* argv[]){
    if (argc!=1){

        smallcudalib::MappedFile mappedfile(argv[1]);
        smallcudalib::SafeTensor safetensor(mappedfile);

        if (argc==3) {
            smallcudalib::MappedFile mappedfile2(argv[2]);
            smallcudalib::SafeTensor gemv_pytorch(mappedfile2);

            smallcudalib::TensorView Y = gemv_pytorch.get("y");
            smallcudalib::TensorView x = gemv_pytorch.get("x");

            std::string layer_name = "mtp.layers.0.mlp.up_proj.weight";

            smallcudalib::TensorView W = safetensor.get(layer_name);

            std::vector<uint16_t> y_cpp = gemv<uint16_t>(smallcudalib::to_bf16_vector(W), smallcudalib::to_bf16_vector(x), W.shape[0], W.shape[1]);

            std::vector<uint16_t> Y_vect = smallcudalib::to_bf16_vector(Y);

            std::cout << "max rel error = " << max_rel_error(y_cpp, Y_vect) << "\n";
        }
    }
}
