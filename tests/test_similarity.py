import numpy as np
import pandas as pd
import pytest
import scipy.spatial

import audmath


@pytest.mark.parametrize(
    "u, v, expected",
    [
        (
            [1],
            [0.5],
            1.0,
        ),
        (
            [1, 0],
            [0, 1],
            0.0,
        ),
        (
            [1, 0],
            [1, 0],
            1.0,
        ),
        (
            [1, 0],
            [-1, 0],
            -1.0,
        ),
        (
            [[1, 0]],
            [0, 1],
            np.array([0]),
        ),
        (
            [1, 0],
            [[0, 1]],
            np.array([0]),
        ),
        (
            [[1, 0]],
            [[0, 1]],
            np.array([[0]]),
        ),
        (
            [[1, 0], [0, 1]],
            [0, 1],
            np.array([0, 1]),
        ),
        (
            [1, 0],
            [[0, 1], [1, 0]],
            np.array([0, 1]),
        ),
        (
            [[1, 0], [0, 1]],
            [[0, 1]],
            np.array([[0], [1]]),
        ),
        (
            [[1, 0]],
            [[0, 1], [1, 0]],
            np.array([[0, 1]]),
        ),
        (
            [[1, 0], [0, 1]],
            [[0, 1], [1, 0]],
            np.array([[0, 1], [1, 0]]),
        ),
        (
            [[1, 0], [0, 1]],
            [[1, 0], [0, 1], [-1, 0]],
            np.array([[1, 0, -1], [0, 1, 0]]),
        ),
        (
            [[1, 0], [0, 1]],
            [[1, 1], [1, 1]],
            np.array(
                [
                    [1 / np.sqrt(2), 1 / np.sqrt(2)],
                    [1 / np.sqrt(2), 1 / np.sqrt(2)],
                ]
            ),
        ),
        (
            [0.23, 0.58],
            [0.12, 0.36],
            1
            - scipy.spatial.distance.cosine(
                [0.23, 0.58],
                [0.12, 0.36],
            ),
        ),
    ],
)
def test_similarity(u, v, expected):
    similarity = audmath.similarity(u, v)
    np.testing.assert_allclose(similarity, expected)
    if isinstance(expected, np.ndarray):
        assert similarity.shape == expected.shape


@pytest.mark.parametrize(
    "u, v, expected",
    [
        (
            [1],
            [1],
            1.0,
        ),
        (
            [[1], [1]],
            [1],
            np.array([1, 1]),
        ),
        (
            [1],
            [[1], [1]],
            np.array([1, 1]),
        ),
        (
            [[1], [1]],
            [[1], [1]],
            np.array([[1, 1], [1, 1]]),
        ),
        (
            [[1, 0], [1, 0]],
            [[1, 0], [1, 0]],
            np.array([[1, 1], [1, 1]]),
        ),
        (
            [[1, 0], [0, 1]],
            [[0, 1], [1, 0]],
            np.array([[0, 1], [1, 0]]),
        ),
    ],
)
def test_distance_shapes(u, v, expected):
    for u in [u, np.array(u), to_pandas(u)]:
        for v in [v, np.array(v), to_pandas(v)]:
            similarity = audmath.similarity(u, v)
            np.testing.assert_allclose(similarity, expected)
            if isinstance(expected, np.ndarray):
                assert similarity.shape == expected.shape


def to_pandas(x):
    x = np.array(x)
    if x.ndim < 2:
        x_pandas = pd.Series(x, name="0")
    else:
        x_pandas = pd.DataFrame(
            data=x,
            columns=[str(n) for n in range(x.shape[-1])],
        )
    return x_pandas


@pytest.mark.parametrize(("length", "value"), [(512, 16), (128, 1e-5)])
def test_similarity_float16_norm_range(length, value):
    x = np.full(length, value, dtype=np.float16)
    rows = np.stack((x, -x))
    assert audmath.similarity(x, x) == 1
    similarities = audmath.similarity(x, rows)
    np.testing.assert_array_equal(similarities, [1, -1])
    assert similarities.dtype == np.float16

    for lhs, rhs in (
        (x, rows.astype(np.float32)),
        (x.astype(np.float32), rows),
    ):
        mixed = audmath.similarity(lhs, rhs)
        np.testing.assert_allclose(mixed, [1, -1], rtol=1e-6)
        assert mixed.dtype == np.float32

    np.testing.assert_array_equal(x, np.full(length, value, dtype=np.float16))
