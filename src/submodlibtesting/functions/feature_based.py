from typing import Literal, Union

import torch
import triton
import triton.language as tl

from .base import BaseFunction


def _calculate_gains_triton(concave_func):
    @triton.jit
    def _kernel(
        data_ptr,
        idxs,
        idx_mask,
        current_values,
        max_values,
        n: tl.constexpr,
        d: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N_IDX,
        threshold: tl.constexpr,
    ):
        gains = tl.zeros([N_IDX], dtype=data_ptr.dtype.element_ty)
        d_range = tl.arange(0, BLOCK_D)
        concave_func_sum = 0.0
        for d_off in range(0, d, BLOCK_D):
            d_idx = d_range + d_off
            d_mask = d_idx < d
            data_block = tl.load(
                data_ptr + idxs[:, None] * n + d_idx[None, :],
                mask=idx_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            cur_vals_block = tl.load(current_values + d_idx, mask=d_mask, other=0.0)
            gains += tl.sum(concave_func(cur_vals_block + data_block), axis=1)
            concave_func_sum += tl.sum(concave_func(cur_vals_block))
        return gains - concave_func_sum

    return _kernel


@triton.jit
def _update_gains_triton(
    best_vec,
    current_values,
    max_values,
    n: tl.constexpr,
    d: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    threshold: tl.constexpr,
):
    n_range = tl.arange(0, BLOCK_N)
    for n_off in range(0, n, BLOCK_N):
        n_idx = n_range + n_off
        n_mask = n_idx < n
        data_block = tl.load(best_vec + n_idx, mask=n_mask)
        cur_vals_block = tl.load(current_values + n_idx, mask=n_mask)
        cur_vals_block += data_block
        tl.store(current_values + n_idx, cur_vals_block, mask=n_mask)


@triton.jit
def log1p(x):
    return 1 + tl.log(x)


class FeatureBased(BaseFunction):
    def __init__(
        self,
        data: torch.Tensor,
        concave_func: Union[Literal["log", "sqrt", "sigmoid"], triton.JITFunction],
    ):
        triton_concave_func = {
            "log": log1p,
            "sqrt": tl.sqrt,
            "sigmoid": tl.sigmoid,
        }.get(concave_func, concave_func)
        calc_gains = _calculate_gains_triton(triton_concave_func)
        super().__init__(data, calc_gains, _update_gains_triton)
