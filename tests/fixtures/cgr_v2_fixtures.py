"""Offline synthetic fixtures for cgr_enter v2.0.0 unit and regression tests.

Strictly separated from live Google Drive checks (see ``cgr_enter.live_checks``).
No synthetic numbers here may ever be reported as empirical study results.
"""

from __future__ import annotations

import numpy as np


def make_visium_hex_grid(nx: int = 12, ny: int = 12, spacing: float = 1.0) -> np.ndarray:
    """Return a clean hexagonal Visium-like spot lattice of shape (nx*ny, 2)."""
    pts = []
    for row in range(ny):
        for col in range(nx):
            x = col * spacing + (0.5 * spacing if row % 2 == 1 else 0.0)
            y = row * spacing * (np.sqrt(3.0) / 2.0)
            pts.append((x, y))
    return np.asarray(pts, dtype=float)


def make_block_sbm(
    block_sizes: tuple[int, ...] = (15, 15, 15),
    p_in: float = 0.55,
    p_out: float = 0.04,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a symmetric binary adjacency matrix from a stochastic block model."""
    rng = np.random.default_rng(seed)
    n = sum(block_sizes)
    labels = np.concatenate([np.full(sz, i, dtype=int) for i, sz in enumerate(block_sizes)])
    adj = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if labels[i] == labels[j] else p_out
            if rng.random() < p:
                adj[i, j] = adj[j, i] = 1.0
    return adj, labels


def make_equicorrelated_matrix(dim: int, rho: float) -> np.ndarray:
    """Return a dim x dim equicorrelated positive-definite correlation matrix."""
    mat = np.full((dim, dim), float(rho), dtype=float)
    np.fill_diagonal(mat, 1.0)
    return mat
