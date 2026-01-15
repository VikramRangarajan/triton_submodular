#include <torch/extension.h>
#include <vector>

// Forward declaration of the CUDA function
std::vector<torch::Tensor> stochastic_greedy_cuda(
    torch::Tensor sim_matrix,
    int budget,
    float epsilon
);

// PyTorch binding
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stochastic_greedy_cuda", &stochastic_greedy_cuda, "Stochastic Greedy CUDA");
}