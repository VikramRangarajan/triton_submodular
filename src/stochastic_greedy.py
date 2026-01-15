import torch
import os

from torch.utils.cpp_extension import load

_ext = load(
    name="stochastic_greedy_cuda",
    sources=[
        os.path.join(os.path.dirname(__file__), "stochastic_greedy_ext.cpp"),
        os.path.join(os.path.dirname(__file__), "stochastic_greedy.cu"),
    ],
    verbose=True,
)

def stochastic_greedy_cuda(sim_matrix: torch.Tensor, budget: int, epsilon: float = 0.1):
    """
    Python wrapper for CUDA stochastic greedy subset selection.

    Args:
        sim_matrix (torch.Tensor): [n, n] similarity matrix (float32, CUDA).
        budget (int): Number of items to select.
        epsilon (float): Error tolerance parameter.

    Returns:
        tuple: (greedy_indices, greedy_rewards)
    """
    return _ext.stochastic_greedy_cuda(sim_matrix, budget, epsilon)
