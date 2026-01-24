from typing import Literal
from ..functions.base import BaseFunction  # ty: ignore[unresolved-import]
from .lazy_greedy import LazyGreedy, LazyGreedyTriton
from .stochastic_greedy import StochasticGreedy, StochasticGreedyTriton

OptimizerType = Literal[
    "StochasticGreedy", "StochasticGreedyTriton", "LazyGreedy", "LazyGreedyTriton"
]


def create_optimizer(optimizer_type: OptimizerType, function: BaseFunction, **kwargs):
    if optimizer_type == "LazyGreedy":
        return LazyGreedy(function)
    if optimizer_type == "LazyGreedyTriton":
        return LazyGreedyTriton(function)
    if optimizer_type == "StochasticGreedy":
        return StochasticGreedy(function, **kwargs)
    if optimizer_type == "StochasticGreedyTriton":
        return StochasticGreedyTriton(function, **kwargs)
    raise ValueError(f"Unknown optimizer: {optimizer_type}")
