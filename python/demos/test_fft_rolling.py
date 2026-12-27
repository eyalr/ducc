"""Check rolling contexts against full recomputation."""

import ducc0.fft as fft
import numpy as np
import pytest

from fft_rolling import RollingLogMel, RollingWelch


def test_rolling_logmel():
    n, hop, nframes, shift = 400, 160, 98, 10
    w = np.hanning(n).astype(np.float32)
    bins = np.arange(n//2+1)[:, None]
    centers = np.linspace(0, n//2, 66)[1:-1]
    filters = np.maximum(0, 1 - np.abs(bins-centers)/(n/130)).astype(w.dtype)
    plan = fft.PowerFilterBank(filters)
    rolling = RollingLogMel(w, hop, filters, nframes, shift)
    assert rolling.context_samples == 15920
    rng = np.random.default_rng(91243)
    x = rng.normal(size=rolling.context_samples + 23*shift*hop).astype(w.dtype)

    for i in range(24):
        clip = x[i*shift*hop:i*shift*hop+rolling.context_samples]
        got = rolling.update(clip)
        expected = plan.apply(clip, w, hop, log_floor=1e-10)
        np.testing.assert_array_equal(got, expected)
        if i == 0:
            first, first_copy = got, got.copy()
        else:
            got.fill(0)
    np.testing.assert_array_equal(first, first_copy)

    rolling.reset()
    clip = x[:rolling.context_samples]
    np.testing.assert_array_equal(rolling.update(clip), first_copy)
    with pytest.raises(ValueError, match="contiguous context"):
        rolling.update(clip[::-1])
    clip = x[-rolling.context_samples:]
    np.testing.assert_array_equal(rolling.update(clip),
                                  plan.apply(clip, w, hop, log_floor=1e-10))


@pytest.mark.parametrize("n,hop,nframes,shift", [
    (256, 64, 7, 1), (256, 64, 16, 4), (256, 64, 17, 6), (257, 64, 9, 13),
])
def test_rolling_welch(n, hop, nframes, shift):
    fs = 360
    w = np.hanning(n)
    rolling = RollingWelch(w, hop, fs, nframes, shift)
    rng = np.random.default_rng(19167)
    x = rng.normal(size=rolling.context_samples + 13*shift*hop)
    for start in range(0, 14*shift*hop, shift*hop):
        clip = x[start:start+rolling.context_samples]
        got = rolling.update(clip)
        expected = fft.welch_density(clip, w, hop, fs)
        np.testing.assert_allclose(got, expected, rtol=2e-14, atol=0)
    rolling.reset()
    zero = rolling.update(np.zeros(rolling.context_samples))
    assert np.all(zero == 0)


@pytest.mark.parametrize("level", [1.e-30, 1.e19])
def test_rolling_welch_float32_range(level):
    w = np.ones(64, dtype=np.float32)
    fs = 65536
    rolling = RollingWelch(w, 16, fs, nframes=7, shift=3)
    x = np.full(rolling.context_samples, level, dtype=w.dtype)
    result = rolling.update(x)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result[0], float(x[0])**2*len(w)/fs, rtol=2e-15, atol=0)
    assert np.all(result[1:] == 0)
