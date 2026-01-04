from submodlib.functions import FacilityLocationFunction
import heapq
from scipy.spatial.distance import pdist, squareform
import numpy as np
from numba import njit


class FLF:
    def __init__(self, data: np.ndarray):
        # mode=dense, metric=euclidean, everything else default
        self.data = data
        self.n = self.data.shape[0]
        self.num_features = self.data.shape[1]

        # Calculate Euclidean distance
        dist_matrix = pdist(self.data, "euclidean")

        # Calculate Euclidean similarity as per C++ implementation
        gamma = 1.0 / self.num_features if self.num_features > 0 else 1.0
        self.similarity_matrix = squareform(np.exp(-gamma * dist_matrix))
        np.fill_diagonal(self.similarity_matrix, 1.0)

        self.similarity_with_nearest_in_effective_x = np.zeros(self.n)

    def get_effective_ground_set(self):
        return set(range(self.n))

    def clear_memoization(self):
        self.similarity_with_nearest_in_effective_x = np.zeros(self.n)

    def marginal_gain_with_memoization(self, greedy_set, elem):
        if elem in greedy_set:
            return 0.0

        gains = (
            self.similarity_matrix[:, elem]
            - self.similarity_with_nearest_in_effective_x
        )
        gains[gains < 0] = 0
        return float(np.sum(gains))

    def update_memoization(self, greedy_set, elem):
        if elem in greedy_set:
            return

        new_similarities = self.similarity_matrix[:, elem]
        self.similarity_with_nearest_in_effective_x = np.maximum(
            self.similarity_with_nearest_in_effective_x, new_similarities
        )

    def maximize(self, budget: float):
        return lazy_greedy_optimize(self, budget)


def lazy_greedy_optimize(f_obj: FLF, budget: float) -> list[tuple[int, float]]:
    greedy_vector: list[tuple[int, float]] = []
    greedy_set: set[int] = set()
    rem_budget: float = budget
    ground_set: set[int] = f_obj.get_effective_ground_set()
    f_obj.clear_memoization()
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


@njit
def _heap_push(heap, item):
    heap.append(item)
    pos = len(heap) - 1
    while pos > 0:
        parent_pos = (pos - 1) // 2
        if heap[pos][0] < heap[parent_pos][0]:
            heap[pos], heap[parent_pos] = heap[parent_pos], heap[pos]
            pos = parent_pos
        else:
            break


@njit
def _heap_pop(heap):
    if len(heap) == 0:
        raise IndexError("heap pop from empty list")

    lastelt = heap.pop()
    if len(heap) == 0:
        return lastelt

    returnitem = heap[0]
    heap[0] = lastelt
    pos = 0
    size = len(heap)
    while True:
        left = 2 * pos + 1
        right = 2 * pos + 2
        smallest = pos
        if left < size and heap[left][0] < heap[smallest][0]:
            smallest = left
        if right < size and heap[right][0] < heap[smallest][0]:
            smallest = right
        if smallest != pos:
            heap[pos], heap[smallest] = heap[smallest], heap[pos]
            pos = smallest
        else:
            break
    return returnitem


@njit
def _lgo_marginal_gain_with_memoization(
    elem, greedy_set, similarity_matrix, similarity_with_nearest_in_effective_x
):
    if elem in greedy_set:
        return 0.0

    total_gain = 0.0
    n = similarity_matrix.shape[0]
    gains_col = similarity_matrix[:, elem]
    for i in range(n):
        gain = gains_col[i] - similarity_with_nearest_in_effective_x[i]
        if gain > 0:
            total_gain += gain
    return total_gain


@njit
def _lgo_update_memoization_inplace(
    elem, greedy_set, similarity_matrix, similarity_with_nearest_in_effective_x
):
    if elem in greedy_set:
        return

    n = similarity_matrix.shape[0]
    new_similarities = similarity_matrix[:, elem]
    for i in range(n):
        if new_similarities[i] > similarity_with_nearest_in_effective_x[i]:
            similarity_with_nearest_in_effective_x[i] = new_similarities[i]


@njit
def lgo(similarity_matrix: np.ndarray, budget: float) -> list[tuple[int, float]]:
    n, _ = similarity_matrix.shape

    similarity_with_nearest_in_effective_x = np.zeros(n)

    greedy_vector = [(0, 0.0)]
    greedy_vector.pop()

    greedy_set = {0}
    greedy_set.clear()

    rem_budget: float = budget
    ground_set = range(n)

    max_heap = [(0.0, 0)]
    max_heap.pop()

    for elem in ground_set:
        marginal_gain = _lgo_marginal_gain_with_memoization(
            elem, greedy_set, similarity_matrix, similarity_with_nearest_in_effective_x
        )
        _heap_push(
            max_heap,
            (
                -marginal_gain,
                elem,
            ),
        )

    iter_count = 0
    N = rem_budget

    while rem_budget > 0 and len(max_heap) > 0:
        current_max = _heap_pop(max_heap)
        current_max = (-current_max[0], current_max[1])

        new_max_bound: float = _lgo_marginal_gain_with_memoization(
            current_max[1],
            greedy_set,
            similarity_matrix,
            similarity_with_nearest_in_effective_x,
        )

        if len(max_heap) == 0 or new_max_bound >= -max_heap[0][0]:
            _lgo_update_memoization_inplace(
                current_max[1],
                greedy_set,
                similarity_matrix,
                similarity_with_nearest_in_effective_x,
            )
            greedy_set.add(current_max[1])

            greedy_vector.append((current_max[1], new_max_bound))
            rem_budget -= 1
            iter_count += 1
        else:
            _heap_push(max_heap, (-new_max_bound, current_max[1]))
    return greedy_vector
