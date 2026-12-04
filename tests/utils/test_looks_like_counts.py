import numpy as np

from segtraq.utils import _looks_like_counts


def test_looks_like_counts_keeps_global_random_state():
    """The sampling must not change the user's global NumPy random state."""
    counts = np.random.default_rng(1).poisson(3, size=5000).astype(float)
    np.random.seed(0)
    state = np.random.get_state()[1].copy()

    assert _looks_like_counts(counts)
    assert np.array_equal(np.random.get_state()[1], state)
