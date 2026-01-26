# Python Facility Location Function Implementation

This is a python-only implementation of the FLF from [submodlib](https://github.com/decile-team/submodlib/). submodlib is not properly distributed for any python versions >3.9, and it's unnecessarily slow. The intended use is for coreset selection in deep learning.

This uses numpy cdist to calculate the pairwise distances between points, which is much faster than submodlib. The lazy greedy optimizer is also implemented and is a 1:1 implementation of submodlib. The optimizer is slower, but the initialization here is much faster.

There is a triton cuda kernel for FLF with the stochastic random algorithm. It outperforms submodlib in the similarity matrix creation (we use torch.cdist) and the greedy selection. On top of this, there is no h2d or d2h transfers making it suitable for deep learning and coreset selection.

# Function State Lists
- All have:
  - current_values, a (d,) vector
  - current_concave_values, a (d,) vector
- All graph functions have a (n, n) similarity matrix instead of the normal (n, d) data
- Graph Cut:
  - row_sums which is calculated at the beginning, which is alpha * sim_matrix.sum(axis=1). This is needed by calculate_gains.
  - current_values, an (n,) vector initialized as sim_matrix.diagonal()
- Facility Location:
  - current_values, an (n,) vector
- Feature Based:
  - Just current_values, but uses a concave function which can likely be done online
- Max Coverage:
  - No changes
- Saturated Coverage:
  - Has a max values, but this does not update

For the calculate_gains signature, we need:
- Data (n x d ptr)
- idxs (vector of indices)
- idx_mask (since idxs is statically shaped)
- current_values
- max_values, an (d,) vector (for saturated coverage and graph cut)
- constexprs: n, d, block_n, block_d, n_idx
- It returns a vector with same length as idxs with the gain for each of the idxs datapoints
- A self.threshold for max coverage (do later)
- NOTE: idxs will have to be statically shaped, so either 1 or a block size.

For the update signature, we need:
- Data (d,) vector
- current_values a (d,) vector
- max_values an (d,) vector (for saturated coverage and graph cut)
- constexprs: n, d, block_n, block_d
- threshold (for max coverage, do later)

After, update should store the best_idx and best_gain in the output (probably won't be included) and make the best_idx invalid to choose afterward

The kernel signature should have:
- Data (n x d)
- out_indices and out_gains (budget,) vectors.
- current_values (d,) vector
- max_values (d,) vector
- Everything else
- constexprs: n, d, budget, block_n, block_d, others
