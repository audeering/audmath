import numpy as np
import pytest

import audmath


@pytest.mark.parametrize(
    ("dtype", "large", "tiny"),
    [(np.float16, 300, 1e-4), (np.float32, 1e20, 1e-25), (np.float64, 1e200, 1e-200)],
)
def test_rms_avoids_intermediate_float_overflow_and_underflow(dtype, large, tiny):
    values = np.asarray(
        [[large, -large], [tiny, -tiny], [0, 0], [np.nan, 1], [np.inf, 1]],
        dtype=dtype,
    )

    with np.errstate(over="raise"):
        result = audmath.rms(values, axis=1, keepdims=True)

    assert result.dtype == values.dtype
    np.testing.assert_array_equal(result[:, 0], values[:, 0])
    assert isinstance(audmath.rms(values[0]), dtype)
    assert audmath.rms(values[0]) == values[0, 0]


def test_rms_preserves_no_reduction_and_boolean_inputs():
    scalar = np.array(-3, dtype=np.float32)
    assert audmath.rms(scalar, axis=()) == np.float32(3)
    assert audmath.rms(np.array([True, False])) == np.sqrt(0.5)
