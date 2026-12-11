import hashlib

import numpy as np
import torch


def bag_rng(seed, key, index):
    digest = hashlib.sha256(f"{seed}:{index}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def select_cells(counts, rng, budget, policy):
    offsets = np.r_[0, np.cumsum(counts)]
    total = int(offsets[-1])
    size = min(budget, total)
    if policy == "uniform":
        drawn = np.sort(rng.choice(total, size, replace=False))
        return [drawn[(drawn >= a) & (drawn < b)] - a
                for a, b in zip(offsets[:-1], offsets[1:])]
    if policy != "sample_balanced":
        raise ValueError(f"Unknown sampling policy {policy}")
    quotas = np.zeros(len(counts), dtype=int)
    for _ in range(size):
        eligible = np.flatnonzero(quotas < counts)
        lowest = quotas[eligible].min()
        quotas[rng.choice(eligible[quotas[eligible] == lowest])] += 1
    return [np.sort(rng.choice(n, k, replace=False)) for n, k in zip(counts, quotas)]


def collate(bags, device):
    longest = max(len(x) for x, _ in bags)
    values = np.zeros((len(bags), longest, bags[0][0].shape[1]), dtype=np.float32)
    mask = np.zeros(values.shape[:2], dtype=bool)
    for i, (cells, _) in enumerate(bags):
        values[i, :len(cells)] = cells
        mask[i, :len(cells)] = True
    labels = np.array([label for _, label in bags], dtype=np.float32)
    return tuple(torch.as_tensor(x, device=device) for x in (values, mask, labels))
