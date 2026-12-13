"""Check the thumbnail distance and exclusion of a screenshot's own row."""

import numpy as np
import pytest
from visual_overlap import nearest, pooled


@pytest.mark.parametrize("side", [16, 64])
def test_nearest_matches_direct_distances_and_leaves_self_out(side):
    data = np.random.default_rng(7).integers(0, 256, size=(7, 64, 64, 3), dtype=np.uint8)
    thumbs = pooled(data, side)
    distances = np.sqrt(((thumbs[:, None] - thumbs[None, :]) ** 2).mean((2, 3, 4)))
    np.fill_diagonal(distances, np.inf)
    indices, errors = nearest(thumbs, thumbs, same=True, chunk=3)
    np.testing.assert_array_equal(indices, distances.argmin(1))
    np.testing.assert_allclose(errors, distances.min(1))
    found, exact = nearest(thumbs[2:4], thumbs)
    np.testing.assert_array_equal(found, [2, 3])
    np.testing.assert_array_equal(exact, [0, 0])
