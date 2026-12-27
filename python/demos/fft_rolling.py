"""Fixed-context features for a caller-owned, hop-aligned input ring.

Call update with a contiguous 1D view containing exactly context_samples
samples. Each successive context starts shift * hop samples after the
previous one. The overlapping samples must match the previous context
exactly. Call reset before the next update after any discontinuity, such as a
seek, dropped input, or a new recording. Updates are serial, and a failed
update resets the history. Results own their memory. The helper retains no
input samples.

For example, yield 98-frame logmel contexts from 16 kHz recordings, emitting
one result every ten hops. Pass the model's nonnegative mel weights with one
row per one-sided FFT bin (201 rows for a 400-sample window). Each recording's
samples, the weights, and the window use the same float32 or float64 dtype.

    def logmel_contexts(recordings, mel_weights):
        import numpy as np
        from fft_rolling import RollingLogMel

        hop, shift = 160, 10
        window = np.hanning(400).astype(mel_weights.dtype)
        rolling = RollingLogMel(window, hop, mel_weights, nframes=98, shift=shift)
        span = rolling.context_samples
        for x in recordings:
            rolling.reset()
            for start in range(0, len(x) - span + 1, shift * hop):
                yield rolling.update(x[start:start + span])

RollingWelch returns a one-sided PSD without detrending. It computes and
accumulates windowed power in float64, including for float32 input. The helpers
use NumPy and ducc0 and accept float32 or float64 inputs.
"""

import operator

import ducc0.fft as fft
import numpy as np


class _Rolling:
    def __init__(self, window, hop, nframes, shift, nthreads):
        window = np.array(window, copy=True, order="C")
        if window.ndim != 1 or window.size == 0:
            raise ValueError("window must be a nonempty one-dimensional array")
        if window.dtype not in (np.float32, np.float64):
            raise TypeError("window must use float32 or float64")
        self._dtype = window.dtype
        self._window = window
        self._hop, self._nframes, self._shift = map(operator.index, (hop, nframes, shift))
        if min(self._hop, self._nframes, self._shift) < 1:
            raise ValueError("hop, nframes and shift must be positive")
        self._nthreads = operator.index(nthreads)
        self._context_samples = window.size + (self._nframes-1) * self._hop
        self.reset()

    @property
    def context_samples(self):
        """Number of samples in the complete context passed to update."""
        return self._context_samples

    def reset(self):
        """Discard feature history so the next update computes a full context."""
        self._valid = False
        self._start = 0

    def _allocate(self, columns, dtype):
        self._history = np.empty((self._nframes, columns), dtype=dtype)
        needs_wrap = self._shift < self._nframes and self._nframes % self._shift != 0
        self._scratch = (np.empty((self._shift, columns), dtype=dtype)
                         if needs_wrap else None)

    def update(self, context):
        """Return a fresh result for the complete context ending at this update."""
        try:
            context = np.asarray(context)
            if context.shape != (self.context_samples,) or not context.flags.c_contiguous:
                raise ValueError("expected a contiguous context of context_samples samples")
            if context.dtype != self._dtype:
                raise TypeError("context and window dtypes must match")
            if self._valid and self._shift < self._nframes:
                start = self._start
                end = start+self._shift
                entering = context[(self._nframes-self._shift)*self._hop:]
                if end <= self._nframes:
                    self._compute(entering, self._history[start:end])
                else:
                    self._compute(entering, self._scratch)
                    first = self._nframes-start
                    self._history[start:] = self._scratch[:first]
                    self._history[:end-self._nframes] = self._scratch[first:]
                self._start = end % self._nframes
            else:
                self._compute(context, self._history)
                self._start = 0
            result = self._result()
            self._valid = True
            return result
        except Exception:
            self.reset()
            raise


class RollingLogMel(_Rolling):
    """Chronological logmel values with shape (nframes, filters.shape[1])."""

    def __init__(self, window, hop, filters, nframes, shift, *, log_floor=1e-10,
                 nthreads=1):
        super().__init__(window, hop, nframes, shift, nthreads)
        filters = np.asarray(filters)
        if filters.ndim != 2 or filters.shape[0] != len(self._window)//2+1:
            raise ValueError("filters must have one row per one-sided FFT bin")
        if filters.dtype != self._dtype:
            raise TypeError("filters and window dtypes must match")
        self._plan = fft.PowerFilterBank(filters)
        self._log_floor = float(log_floor)
        if not np.isfinite(self._log_floor) or self._log_floor <= 0:
            raise ValueError("log_floor must be finite and positive")
        self._allocate(filters.shape[1], self._dtype)

    def _compute(self, clip, out):
        self._plan.apply(clip, self._window, self._hop, log_floor=self._log_floor,
                         nthreads=self._nthreads, out=out)

    def _result(self):
        if self._start == 0:
            return self._history.copy()
        return np.concatenate((self._history[self._start:], self._history[:self._start]))


class RollingWelch(_Rolling):
    """One-sided float64 Welch density for the current context, without detrend."""

    def __init__(self, window, hop, fs, nframes, shift, *, nthreads=1):
        super().__init__(window, hop, nframes, shift, nthreads)
        fs = float(fs)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be finite and positive")
        w = self._window.astype(np.float64, copy=False)
        peak = np.max(np.abs(w))
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError("window must have finite and positive energy")
        # Apply the Welch normalization before squaring. Rescale the window
        # first so that calculating its norm also covers extreme input scales.
        w /= peak
        w /= np.linalg.norm(w)
        w /= np.sqrt(self._nframes)
        w /= np.sqrt(fs)
        self._window = w
        self._interior = slice(1, (len(w)+1)//2)
        self._allocate(len(w)//2+1, np.float64)

    def _compute(self, clip, out):
        fft.windowed_spectrum(clip.astype(np.float64, copy=False), self._window,
                              self._hop, power=True, nthreads=self._nthreads,
                              out=out)

    def _result(self):
        density = self._history.sum(axis=0)
        density[self._interior] *= 2
        return density
