"""Delayed voluntary feedback, so impedance has something to do.

Biological impedance exists because voluntary correction is late.  Intrinsic
muscle mechanics and short spinal loops act within 0-80 ms; transcortical
corrections need more than 100 ms.  Co-contraction buys a zero-latency
stabiliser that feedback cannot provide.

If the tracking loop and the MC_T term both read the same instantaneous state,
then at the elbow

    tau2 = (kp + Ke) (q2* - q2) - (kd + Be) dq2,

so Ke is indistinguishable from extra servo gain and a well-tuned zero-delay
servo can only be made worse by adding it.  Every MC_T comparison must
therefore run with the voluntary loop delayed and the impedance term not.
"""

from __future__ import annotations

from collections import deque

import numpy as np

# The human voluntary loop is ~100 ms, but this twin's payload runs at 2.56 Hz
# against 0.74 Hz in the human cup-and-ball paradigm -- about 3.5x faster.
# Matching the dimensionless product (delay x payload frequency) gives
# 100 ms / 3.5 ~ 30 ms.
DEFAULT_VOLUNTARY_DELAY_S = 0.03


class DelayedState:
    """Ring buffer returning the limb state as the voluntary loop sees it.

    ``push`` stores the current state and returns the state delayed by
    ``delay_s``.  Before the buffer fills, the oldest available sample is
    returned, which is the correct behaviour at trial start.
    """

    def __init__(self, delay_s: float = DEFAULT_VOLUNTARY_DELAY_S, dt: float = 1e-3):
        self.delay_s = max(float(delay_s), 0.0)
        self.dt = float(dt)
        self.n_steps = max(int(round(self.delay_s / self.dt)), 0)
        self._buf: deque = deque(maxlen=self.n_steps + 1)

    def reset(self) -> None:
        self._buf.clear()

    def push(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._buf.append((np.array(q, dtype=float), np.array(v, dtype=float)))
        q_d, v_d = self._buf[0]
        return q_d, v_d

    def __repr__(self) -> str:
        return (
            f"DelayedState(delay={1e3 * self.delay_s:.0f} ms, "
            f"{self.n_steps} steps at dt={1e3 * self.dt:.1f} ms)"
        )


# Vision of the cup is slower than proprioception of the limb.  Human visual
# reaction to a moving target is 150-250 ms; scaled by the same 3.5x payload
# frequency ratio as DEFAULT_VOLUNTARY_DELAY_S this is 45-70 ms on the twin.
DEFAULT_CUP_SENSE_DELAY_S = 0.06


class DelayedScalars:
    """Ring buffer for a fixed-length tuple of scalars (e.g. cup angle and rate).

    Separate from :class:`DelayedState` because the cup is sensed on a different
    pathway from the limb: vision or a cup-mounted IMU, not proprioception, so
    its latency is an independent experimental variable.
    """

    def __init__(self, n: int, delay_s: float = 0.0, dt: float = 1e-3):
        self.n = int(n)
        self.delay_s = max(float(delay_s), 0.0)
        self.dt = float(dt)
        self.n_steps = max(int(round(self.delay_s / self.dt)), 0)
        self._buf: deque = deque(maxlen=self.n_steps + 1)

    def reset(self) -> None:
        self._buf.clear()

    def push(self, *values: float) -> tuple[float, ...]:
        if len(values) != self.n:
            raise ValueError(f"expected {self.n} values, got {len(values)}")
        self._buf.append(tuple(float(v) for v in values))
        return self._buf[0]

    def __repr__(self) -> str:
        return (
            f"DelayedScalars(n={self.n}, delay={1e3 * self.delay_s:.0f} ms, "
            f"{self.n_steps} steps at dt={1e3 * self.dt:.1f} ms)"
        )
