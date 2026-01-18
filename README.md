# Python Facility Location Function Implementation

This is a python-only implementation of the FLF from [submodlib](https://github.com/decile-team/submodlib/). submodlib is not properly distributed for any python versions >3.9, and it's unnecessarily slow. The intended use is for coreset selection in deep learning.

This uses numpy cdist to calculate the pairwise distances between points, which is much faster than submodlib. The lazy greedy optimizer is also implemented and is a 1:1 implementation of submodlib. The optimizer is slower, but the initialization here is much faster.

There is a triton cuda kernel for FLF with the stochastic random algorithm. It outperforms submodlib in the similarity matrix creation (we use torch.cdist) and the greedy selection. On top of this, there is no h2d or d2h transfers making it suitable for deep learning and coreset selection.
