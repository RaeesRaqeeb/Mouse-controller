"""
Signal filters for the Air Mouse pipeline.

Implements the velocity-adaptive 1€ (One-Euro) filter from:
    Casiez, Roussel & Vogel, "1€ Filter: A Simple Speed-based Low-pass Filter
    for Noisy Input in Interactive Systems", CHI 2012.

Idea: a first-order low-pass filter whose cutoff frequency rises with the
signal's speed.
    * Hand nearly still  -> low cutoff  -> heavy smoothing, no jitter.
    * Hand moving fast   -> high cutoff -> almost no smoothing, no lag.

    cutoff = min_cutoff + beta * |dx/dt|   (dx/dt itself low-pass filtered)
"""

from __future__ import annotations

import math
from typing import Optional


def smoothing_factor(time_elapsed: float, cutoff_hz: float) -> float:
    """Exponential-smoothing alpha for a 1st-order low-pass at ``cutoff_hz``.

    alpha = 1 / (1 + tau / Te), with tau = 1 / (2*pi*fc).
    """
    if time_elapsed <= 0.0:
        raise ValueError("time_elapsed must be > 0")
    if cutoff_hz <= 0.0:
        raise ValueError("cutoff_hz must be > 0")
    r = 2.0 * math.pi * cutoff_hz * time_elapsed
    return r / (r + 1.0)


class LowPassFilter:
    """Single-pole exponential low-pass filter: s_t = a*x_t + (1-a)*s_{t-1}."""

    def __init__(self, alpha: float = 1.0) -> None:
        self._alpha = 1.0
        self.set_alpha(alpha)
        self._raw: Optional[float] = None
        self._filtered: Optional[float] = None

    def set_alpha(self, alpha: float) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        self._alpha = float(alpha)

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def initialized(self) -> bool:
        return self._filtered is not None

    @property
    def last_raw(self) -> Optional[float]:
        return self._raw

    @property
    def last_filtered(self) -> Optional[float]:
        return self._filtered

    def __call__(self, value: float, alpha: Optional[float] = None) -> float:
        if alpha is not None:
            self.set_alpha(alpha)
        value = float(value)
        if self._filtered is None:
            filtered = value
        else:
            filtered = self._alpha * value + (1.0 - self._alpha) * self._filtered
        self._raw = value
        self._filtered = filtered
        return filtered

    def reset(self) -> None:
        self._raw = None
        self._filtered = None


class OneEuroFilter:
    """Velocity-adaptive low-pass filter for one scalar channel.

    Parameters
    ----------
    min_cutoff : Hz. Lower -> less jitter when still, but more lag at slow speed.
    beta       : speed coefficient. Higher -> less lag during fast motion.
    d_cutoff   : Hz cutoff for the derivative estimate (1.0 is the paper default).
    freq       : initial sampling-rate guess in Hz; re-estimated from timestamps.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
        freq: float = 30.0,
    ) -> None:
        if freq <= 0:
            raise ValueError("freq must be > 0")
        self.freq = float(freq)
        self._initial_freq = float(freq)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = LowPassFilter()
        self._dx = LowPassFilter()
        self._t_prev: Optional[float] = None
        self._last_cutoff: float = self._min_cutoff

    # --- validated, live-tunable parameters -------------------------------
    @property
    def min_cutoff(self) -> float:
        return self._min_cutoff

    @min_cutoff.setter
    def min_cutoff(self, value: float) -> None:
        if value <= 0:
            raise ValueError("min_cutoff must be > 0")
        self._min_cutoff = float(value)

    @property
    def beta(self) -> float:
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        if value < 0:
            raise ValueError("beta must be >= 0")
        self._beta = float(value)

    @property
    def d_cutoff(self) -> float:
        return self._d_cutoff

    @d_cutoff.setter
    def d_cutoff(self, value: float) -> None:
        if value <= 0:
            raise ValueError("d_cutoff must be > 0")
        self._d_cutoff = float(value)

    @property
    def last_cutoff(self) -> float:
        """Cutoff frequency (Hz) used on the most recent sample."""
        return self._last_cutoff

    @property
    def initialized(self) -> bool:
        return self._x.initialized

    @property
    def value(self) -> Optional[float]:
        return self._x.last_filtered

    def __call__(self, x: float, timestamp: Optional[float] = None) -> float:
        """Filter one sample. ``timestamp`` is in seconds (monotonic clock)."""
        x = float(x)
        if self._t_prev is not None and timestamp is not None:
            dt = timestamp - self._t_prev
            if dt > 0:
                self.freq = 1.0 / dt
            # dt <= 0 (duplicate timestamp): keep the previous frequency estimate.
        if timestamp is not None:
            self._t_prev = timestamp

        te = 1.0 / self.freq
        if self._x.initialized:
            dx = (x - self._x.last_raw) * self.freq
        else:
            dx = 0.0
        edx = self._dx(dx, smoothing_factor(te, self._d_cutoff))
        cutoff = self._min_cutoff + self._beta * abs(edx)
        self._last_cutoff = cutoff
        return self._x(x, smoothing_factor(te, cutoff))

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._t_prev = None
        self.freq = self._initial_freq
        self._last_cutoff = self._min_cutoff
