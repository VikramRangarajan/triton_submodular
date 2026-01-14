import numpy as np
import torch


class FLF_GPU:
    def __init__(self, data: torch.Tensor):
        # data = data.cpu()  # THIS LINE SPEEDS EVERYTHING UP GREATLY
        self.device = data.device
        self.n, self.d = data.shape
        dist_matrix = torch.cdist(data, data, p=2)
        gamma = 1.0 / self.d
        self.sim_matrix = torch.exp(-gamma * dist_matrix)
        self.current_max_sims = torch.zeros(
            self.n, dtype=self.sim_matrix.dtype, device=self.device
        )

    @torch.compile(mode="reduce-overhead")
    def maximize(
        self, budget: int, epsilon: float = 0.1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        budget: Number of items to select.
        epsilon: Error tolerance parameter. determines sample size.
                 Smaller epsilon = larger sample size = closer to optimal but slower.
        """
        greedy_indices = torch.empty(budget, device=self.device, dtype=torch.long)
        greedy_rewards = torch.empty(
            budget, device=self.device, dtype=self.sim_matrix.dtype
        )
        all_indices = torch.arange(self.n, device=self.device, dtype=torch.long)
        swaps = torch.empty((budget, 2, 2), device=self.device, dtype=torch.long)
        _range = torch.arange(budget, device=self.device, dtype=torch.long)
        _range = torch.flip(_range, (0,))
        swaps[:, 0, 0] = _range
        swaps[:, 1, 1] = _range

        # Calculate sample size for Stochastic Greedy
        # Formula: (N / K) * log(1 / epsilon)
        # We clip it between 1 and N
        sample_size = int((self.n / budget) * -np.log(epsilon))
        sample_size = max(1, min(sample_size, self.n))
        for i in range(budget):
            # --- 1. Random Sampling (GPU) ---
            # Get indices of available elements
            # available_indices = all_indices[self.mask]
            last_idx = budget - i - 1
            available_indices = all_indices[: last_idx + 1]

            # current_pool_size = available_indices.numel()
            current_pool_size = available_indices.shape[0]

            perm = torch.randperm(current_pool_size, device=self.device)[:sample_size]
            candidates = available_indices[perm]

            # --- 2. Batch Gain Calculation (GPU) ---
            # Extract rows corresponding to candidates
            # Shape: (Sample_Size, N)
            cand_rows = self.sim_matrix[candidates]

            # Calculate Marginal Gains in Parallel
            # Gain(e) = sum( max(sim_matrix[e] - current_max_sims, 0) )
            # We broadcast current_max_sims (1, N) across cand_rows (S, N)

            # delta shape: (Sample_Size, N)
            delta = torch.clamp(cand_rows - self.current_max_sims.unsqueeze(0), min=0)

            # gains shape: (Sample_Size,)
            gains = torch.sum(delta, dim=1)

            # --- 3. Selection (GPU) ---
            best_gain, best_arg_idx = gains.max(0)
            best_global_idx = candidates[best_arg_idx]

            # --- 4. Update State (GPU) ---
            greedy_indices[i] = best_global_idx
            greedy_rewards[i] = best_gain

            # Update the max similarity vector
            # We compare the current max vector with the newly selected row
            self.current_max_sims = torch.max(
                self.current_max_sims, self.sim_matrix[best_global_idx]
            )

            # Remove selected from pool
            bgi = best_global_idx
            swaps[i][0][1].copy_(bgi)
            swaps[i][1][0].copy_(bgi)
            all_indices[swaps[i][0]] = all_indices[swaps[i][1]]

        return greedy_indices, greedy_rewards
