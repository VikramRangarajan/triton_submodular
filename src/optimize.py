import heapq
from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist


class FLF:
    def __init__(
        self,
        data: np.ndarray,
        sim_matrix: Literal["submodlib", "apricot"] = "submodlib",
    ):
        # mode=dense, metric=euclidean, everything else default
        self.data = data
        self.n = self.data.shape[0]
        self.num_features = self.data.shape[1]

        # Calculate Euclidean distance

        if sim_matrix == "submodlib":
            dist_matrix = cdist(self.data, self.data, "euclidean")
            # Calculate Euclidean similarity as per C++ implementation
            gamma = 1.0 / self.num_features if self.num_features > 0 else 1.0
            self.similarity_matrix = np.exp(-gamma * dist_matrix)
        else:
            dist_matrix = cdist(self.data, self.data, "sqeuclidean")
            self.similarity_matrix = dist_matrix.max() - dist_matrix

        self.similarity_with_nearest_in_effective_x = np.zeros(self.n)

    def marginal_gain_with_memoization(self, greedy_set, elem):
        if elem in greedy_set:
            return 0.0

        gains = (
            self.similarity_matrix[elem] - self.similarity_with_nearest_in_effective_x
        )
        gains[gains < 0] = 0
        return float(np.sum(gains))

    def update_memoization(self, greedy_set, elem):
        if elem in greedy_set:
            return

        new_similarities = self.similarity_matrix[elem]
        self.similarity_with_nearest_in_effective_x = np.maximum(
            self.similarity_with_nearest_in_effective_x, new_similarities
        )

    def maximize(self, budget: float):
        return lazy_greedy_optimize(self, budget)


def lazy_greedy_optimize(f_obj: FLF, budget: float) -> list[tuple[int, float]]:
    greedy_vector: list[tuple[int, float]] = []
    greedy_set: set[int] = set()
    rem_budget: float = budget
    ground_set: set[int] = set(range(f_obj.n))
    max_heap: list[tuple[float, int]] = []
    for elem in ground_set:
        heapq.heappush(
            max_heap,
            (
                -f_obj.marginal_gain_with_memoization(greedy_set, elem),
                elem,
            ),
        )

    while rem_budget > 0:
        current_max = heapq.heappop(max_heap)
        current_max = (-current_max[0], current_max[1])
        new_max_bound: float = f_obj.marginal_gain_with_memoization(
            greedy_set, current_max[1]
        )
        if new_max_bound >= -max_heap[0][0]:
            f_obj.update_memoization(greedy_set, current_max[1])
            greedy_set.add(current_max[1])

            greedy_vector.append((current_max[1], new_max_bound))
            rem_budget -= 1
        else:
            heapq.heappush(max_heap, (-new_max_bound, current_max[1]))
    return greedy_vector
