import numpy as np
import pandas as pd
import pytest

import audmath


@pytest.mark.parametrize("value", [1, -1, 1001, -1001])
def test_pandas_timedelta_preserves_nanoseconds(value):
    duration = pd.Timedelta(value, unit="ns")
    expected = np.timedelta64(value, "ns") / np.timedelta64(1, "s")
    assert audmath.duration_in_seconds(duration) == expected
    assert audmath.duration_in_seconds(duration, sampling_rate=16000) == expected
