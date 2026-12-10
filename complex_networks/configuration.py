"""Random stub matching for a prescribed degree sequence."""

import numpy as np


def sample_degree_sequence(n, support, probabilities, rng):
    """Draw degrees and, when necessary, change the parity of one sampled degree."""
    k = np.asarray(support)
    p = np.asarray(probabilities, dtype=float)
    if n < 2 or k.ndim != 1 or not k.size or p.shape != k.shape:
        raise ValueError("supply a degree distribution and at least two vertices")
    if not np.issubdtype(k.dtype, np.integer) or np.any((k < 0) | (k >= n)):
        raise ValueError("degree support must contain integers between 0 and n-1")
    if np.any(~np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
        raise ValueError(
            "probabilities must be finite, nonnegative and have positive sum"
        )
    p = p / p.sum()
    degrees = rng.choice(k, size=n, p=p)
    if degrees.sum() % 2:
        vertex = rng.integers(n)
        eligible = ((k - degrees[vertex]) % 2 == 1) & (p > 0)
        if not eligible.any():
            raise ValueError(
                "this distribution cannot produce an even degree sum for the given n"
            )
        weights = p[eligible]
        degrees[vertex] = rng.choice(k[eligible], p=weights / weights.sum())
    return degrees


def pair_stubs(degrees, rng):
    """Uniformly pair half-edges. The edge list can include loops and repeated pairs."""
    degrees = np.asarray(degrees)
    if (
        degrees.ndim != 1
        or not np.issubdtype(degrees.dtype, np.integer)
        or np.any(degrees < 0)
    ):
        raise ValueError("degrees must be a vector of nonnegative integers")
    if degrees.sum() % 2:
        raise ValueError("stub pairing requires an even degree sum")
    stubs = np.repeat(np.arange(len(degrees)), degrees)
    rng.shuffle(stubs)
    return stubs.reshape(-1, 2)


def simple_projection(multiedges):
    edges = np.sort(np.asarray(multiedges, dtype=int).reshape(-1, 2), axis=1)
    return np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)


def degrees_from_edges(n, edges):
    """Count both ends of each edge, including both ends of a loop."""
    return np.bincount(np.asarray(edges, dtype=int).ravel(), minlength=n)
