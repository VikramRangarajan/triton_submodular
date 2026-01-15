#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

// CUDA kernel to compute marginal gains for candidates
__global__ void marginal_gain_kernel(
    const float* sim_matrix, // [n, n]
    const float* current_max_sims, // [n]
    const int64_t* candidates, // [sample_size]
    float* gains, // [sample_size]
    int n, int sample_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sample_size) {
        int cand = candidates[idx];
        float gain = 0.0f;
        for (int j = 0; j < n; ++j) {
            float delta = sim_matrix[cand * n + j] - current_max_sims[j];
            if (delta > 0.0f) gain += delta;
        }
        gains[idx] = gain;
    }
}

// CUDA stochastic greedy main loop
std::vector<torch::Tensor> stochastic_greedy_cuda(
    torch::Tensor sim_matrix, // [n, n]
    int budget,
    float epsilon
) {
    int n = sim_matrix.size(0);
    auto options_long = torch::TensorOptions().dtype(torch::kInt64).device(sim_matrix.device());
    auto options_float = torch::TensorOptions().dtype(sim_matrix.dtype()).device(sim_matrix.device());

    torch::Tensor current_max_sims = torch::zeros({n}, options_float);
    torch::Tensor greedy_indices = torch::empty({budget}, options_long);
    torch::Tensor greedy_rewards = torch::empty({budget}, options_float);
    torch::Tensor all_indices = torch::arange(n, options_long);

    int sample_size = int((n / float(budget)) * -std::log(epsilon));
    sample_size = std::max(1, std::min(sample_size, n));

    for (int i = 0; i < budget; ++i) {
        int last_idx = n - i - 1;
        torch::Tensor available_indices = all_indices.slice(0, 0, last_idx + 1);
        int current_pool_size = available_indices.size(0);

        // For now, just take [:sample_size]
        torch::Tensor candidates = available_indices.slice(0, 0, std::min(sample_size, current_pool_size));
        int actual_sample_size = candidates.size(0);

        // Compute marginal gains
        torch::Tensor gains = torch::zeros({actual_sample_size}, options_float);

        int threads = 256;
        int blocks = (actual_sample_size + threads - 1) / threads;
        marginal_gain_kernel<<<blocks, threads>>>(
            sim_matrix.data_ptr<float>(),
            current_max_sims.data_ptr<float>(),
            candidates.data_ptr<int64_t>(),
            gains.data_ptr<float>(),
            n,
            actual_sample_size
        );
        cudaDeviceSynchronize();

        // Find best candidate
        auto best = gains.max(0);
        int64_t best_arg_idx = std::get<1>(best).item<int64_t>();
        int64_t best_global_idx = candidates[best_arg_idx].item<int64_t>();
        float best_gain = gains[best_arg_idx].item<float>();

        greedy_indices[i] = best_global_idx;
        greedy_rewards[i] = best_gain;

        // Update current_max_sims
        torch::Tensor best_row = sim_matrix[best_global_idx];
        current_max_sims = torch::max(current_max_sims, best_row);

        // Swap out selected index
        int64_t bgi = best_global_idx;
        int64_t li = last_idx;
        // Find positions in all_indices
        // Since all_indices is just a permutation, we can swap by value
        // But here, bgi is the value, not the position, so we need to find its position
        int64_t pos_bgi = -1;
        int64_t pos_li = -1;
        for (int64_t p = 0; p <= last_idx; ++p) {
            if (all_indices[p].item<int64_t>() == bgi) pos_bgi = p;
            if (all_indices[p].item<int64_t>() == li) pos_li = p;
        }
        if (pos_bgi != -1 && pos_li != -1 && pos_bgi != pos_li) {
            auto tmp = all_indices[pos_bgi].item<int64_t>();
            all_indices[pos_bgi] = all_indices[pos_li];
            all_indices[pos_li] = tmp;
        }
    }

    return {greedy_indices, greedy_rewards};
}

