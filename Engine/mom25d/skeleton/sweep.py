"""Adaptive frequency sweep: S on a whole grid from a few solved frequencies, with error control.

    sweep = AdaptiveSweep(grid, n_ports, accuracy=1e-3)      # at_once: frequencies computed at the same time
    while not sweep.done:
        for freq in sweep.next():
            sweep.add(freq, *solve(freq))    # S and, if known, its estimated error
    S = sweep.values()                   # sweep.error: estimated error, sweep.reason: why it stopped

Interpolation. The full N x N matrix is interpolated by the rational function
of lowest order through all solved points and their mirrored points
S(-f) = conj(S(f)). It is built from two Loewner matrices: the points are
split into a left set (a_i, A_i) and a right set (b_j, B_j), with a and b on
the imaginary axis, and

    L_ij = (A_i - B_j) / (a_i - b_j),    M_ij = (a_i A_i - b_j B_j) / (a_i - b_j),
    H(s) = [B_1 B_2 ...] (M - s L)^-1 [A_1; A_2; ...].

Every solved frequency contributes N poles, not just two as with a common
scalar denominator, so networks with more ports need fewer points. The
mirrored points make the function real in the time domain. Symmetric data
give a symmetric function, and it is the same function whether S, Y or Z is
interpolated.

Error estimate. The interpolant changes only when a delay is taken off the
ports before the interpolation and put back afterwards. A few such delays
give a family of interpolants, all exact at the solved points. Their mean is
the result; their spread shows where the next point is needed and roughly how
large the error is. The second indicator is an honest test: how far off was
the prediction at the points that were solved last? The accuracy is reached
when the spread, a third of that prediction error and the contributions of
unstable poles are all below `accuracy`.

Control points. A narrow resonance between two solved points is invisible to
all members of the family, which then agree on a wrong curve. Therefore the
sweep does not end when the accuracy seems to be reached. It first solves the
middle of the longest gaps, and ends only when `CONTROLS` such points in a row
have been predicted within `accuracy`.

Noise. Data from a solver with finite tolerance cannot be interpolated better
than their own scatter. When four more rounds no longer improve an estimate
that is of the order of this scatter, the sweep stops with the reason "noise";
the result is then the median of the family, which ignores single members with
spurious poles, and `error` tells how good it is.

The result is reciprocal and passive if the data are.
"""

from typing import NamedTuple

import numpy as np

# Delays of the family, as phase in rad at the upper band edge. The first N_MEAN members give the result.
DELAYS = (0.0, 0.4, 0.8, -0.8, -0.4, 1.2)
N_MEAN = 3

# Longest gap allowed between two solved points, in units of their mean distance, by number of ports.
# One- and two-ports have few poles per point and are the first to miss a narrow resonance.
MAX_GAP = {1: 1.7, 2: 2.0}
MAX_GAP_MORE_PORTS = 2.5

# With many processors a round of this many first points takes hardly longer than one of five.
MOST_FIRST_POINTS = 12

# Points in the longest gaps that must be predicted correctly before the sweep may end.
CONTROLS = 3

# The interpolation enlarges the scatter of the data by less than this factor; estimates above are no noise.
# The scatter is the estimated error of the solutions, but at least the rounding of single precision.
NOISE_FACTOR = 30.0
SAME = 1e-9  # frequencies closer than this part of the highest one are the same
ROUNDING = 1e-6

# Several points at the same time only as long as the damped spread exceeds this fraction of the accuracy.
WORTHWHILE = 0.3

# If single members of the family have spurious poles, this multiple of the last two prediction errors counts.
PREDICTION_FACTOR = 3.0


def _solve(A, B):
    """X of A X = B. If the network has fewer poles than the model (lumped elements, constant matrix),
    A is singular and the solution of smallest norm is the right one."""
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=1e-13)[0]


class LoewnerModel:
    """Rational matrix function through the points (x_k, S_k) and their mirrored points (-x_k, conj S_k).

    x: frequencies in ascending order, divided by the upper band edge; S: (K, N, N); delay: taken off all
    ports before the interpolation, as phase in rad at x = 1. The pencil (M, L) is diagonalised once, so
    that evaluating the model on a grid needs only a sum over its poles.
    """

    # real point s0 about which the pencil is diagonalised; far from the data on the imaginary axis
    EXPANSION = 1.0

    def __init__(self, x, S, delay=0.0):
        n_points, n_ports = S.shape[:2]
        self.delay = delay
        self.band = (0.8 * x[0], 1.05 * x[-1])
        S = S * np.exp(1j * x * delay)[:, None, None]
        s = 1j * x

        # The points go alternately to the left and the right set, each together with its mirrored point.
        # With an odd number of points the topmost one is left and its mirrored point right, so that both
        # sets have the same size.
        left = np.arange(0, n_points, 2)
        right = np.arange(1, n_points, 2)
        half = n_points // 2
        left_mirrored = left[:half]
        right_mirrored = np.r_[right, left[half:]]
        a = np.r_[s[left], -s[left_mirrored]]
        b = np.r_[s[right], -s[right_mirrored]]
        A = np.concatenate([S[left], S[left_mirrored].conj()])
        B = np.concatenate([S[right], S[right_mirrored].conj()])

        # Loewner matrices as (n, n, N, N) blocks, then as (n N, n N) matrices
        size = len(a) * n_ports
        difference = (a[:, None] - b)[:, :, None, None]
        L = (A[:, None] - B) / difference
        M = (a[:, None, None, None] * A[:, None] - b[:, None, None] * B) / difference
        L = L.transpose(0, 2, 1, 3).reshape(size, size)
        M = M.transpose(0, 2, 1, 3).reshape(size, size)

        # H(s) = B (M - s L)^-1 A = B (1 - (s - s0) F)^-1 (M - s0 L)^-1 A with F = (M - s0 L)^-1 L
        solution = _solve(M - self.EXPANSION * L, np.c_[L, A.reshape(-1, n_ports)])
        self.eigenvalues, vectors = np.linalg.eig(solution[:, :size])
        self.output = B.transpose(1, 0, 2).reshape(n_ports, -1) @ vectors
        self.input = _solve(vectors, solution[:, size:])

    def __call__(self, y):
        """S at the frequencies y (divided by the upper band edge): (len(y), N, N)."""
        y = np.asarray(y)
        denominator = 1 - (1j * y[:, None] - self.EXPANSION) * self.eigenvalues
        S = (self.output / denominator[:, None]) @ self.input
        return S * np.exp(-1j * y * self.delay)[:, None, None]

    def spurious(self, y):
        """Largest contribution of a narrow unstable pole in the band that is visible on the grid y.

        A passive network has no poles in the right half plane, so these are artefacts of the interpolation.
        """
        lam = self.eigenvalues
        poles = self.EXPANSION + 1 / np.where(abs(lam) < 1e-14, 1e-14, lam)
        in_band = (abs(poles.imag) > self.band[0]) & (abs(poles.imag) < self.band[1])
        unstable = (poles.real > 0) & (poles.real < 0.3) & in_band
        if not unstable.any():
            return 0.0
        poles = poles[unstable]
        output_norm = np.linalg.norm(self.output[:, unstable], axis=0)
        input_norm = np.linalg.norm(self.input[unstable], axis=1)
        residue = output_norm * input_norm / abs(lam[unstable])
        grid_distance = abs(abs(poles.imag) - y[:, None]).min(0)
        return float((residue / np.maximum(grid_distance, poles.real)).max())


def _mean(samples):
    """Mean of the first members of the family: the normal result."""
    return np.mean(samples[:N_MEAN], 0)


def _median(samples):
    """Median of the whole family, real and imaginary part separately: ignores single outliers."""
    return np.median(np.real(samples), 0) + 1j * np.median(np.imag(samples), 0)


class Round(NamedTuple):
    """Assessment of the sweep after one round of new points."""

    n_points: int  # solved frequencies so far
    spread: float  # largest spread of the family on the grid
    miss: float  # error of the previous prediction at the new points
    error: float  # error estimate


class AdaptiveSweep:
    """Chooses frequencies of a grid, takes their solutions and interpolates between them.

    grid: frequencies in Hz (zero is ignored); n_ports: number of ports N; accuracy: allowed error of the
    entries of S; at_once: how many frequencies can be computed at the same time; start: first frequencies as
    fractions of the band (0 = lowest, 1 = highest grid point); max_points: largest number of solved frequencies
    (at least 2).

    The state is assessed once per round, at the first look at `done`, `reason`, `error`, `next` or `values`
    after an `add`. Points computed at the same time should therefore all be added before looking.
    """

    def __init__(self, grid, n_ports, accuracy=1e-3, at_once=1, start=None, max_points=60):
        grid = np.unique(np.asarray(grid, float))
        grid = grid[grid > 0]
        self.grid = grid[np.r_[True, np.diff(grid) > SAME * grid[-1]]]
        self.n_ports = n_ports
        self.accuracy = accuracy
        self.at_once = at_once
        self.max_points = max_points = max(2, max_points)
        self.freqs = np.zeros(0)  # solved frequencies in ascending order, and their S
        self.S = np.zeros((0, n_ports, n_ports), complex)
        self.history = []  # one Round per assessment
        self._scatter = ROUNDING  # of the data, absolute

        self._top = self.grid[-1]
        self._y = self.grid / self._top
        lowest = self._y[0]
        width = 1 - lowest + 1e-30
        if start is None:
            # A band that nearly reaches zero needs a second point near its lower end (skin effect, large
            # capacitances).
            near_zero = () if lowest > 0.015 else ((0.03 - lowest) / width,)
            inner = 0.3, 0.7
            if at_once > 4:
                inner = np.linspace(0, 1, min(at_once, MOST_FIRST_POINTS) - len(near_zero))[1:-1]
            start = (0, *near_zero, *inner, 1)
            if len(start) > max_points:
                start = np.linspace(0, 1, max_points)
        nearest = [int(np.argmin(abs(self._y - lowest - fraction * width))) for fraction in start]
        self._start = [float(self.grid[i]) for i in dict.fromkeys(nearest)]

        self._family = None  # interpolants through all solved points; None = to be built
        self._previous = None  # (family, solved frequencies) of the round before
        self._combine = _mean  # how the family is condensed to one result
        self._error = np.inf
        self._reason = ""
        self._controls = []  # grid indices in the longest gaps that must be looked at before the sweep may end
        self._confirmed = 0  # control points in a row that were predicted correctly

    # ------------------------------------------------------------------ data

    def add(self, freq, S, error=0.0):
        """Take the solution S (N x N) at `freq` in Hz, which need not be on the grid. `error`: how accurate it is."""
        if self._is_solved(freq):
            return
        order = np.argsort(np.r_[self.freqs, freq])
        S = np.asarray(S, complex).reshape(1, self.n_ports, self.n_ports)
        if not np.isfinite(S).all():
            raise ValueError(f"the solution at {freq:g} Hz is not finite")
        self._scatter = max(self._scatter, float(error))
        self.freqs = np.r_[self.freqs, float(freq)][order]
        self.S = np.concatenate([self.S, S])[order]
        self._family = None

    def _is_solved(self, freq):
        return bool(np.any(abs(self.freqs - freq) < SAME * self._top))

    def _open(self):
        """Mask of the grid points that have not been solved."""
        return (abs(self.grid[:, None] - self.freqs) >= SAME * self._top).all(1)

    def _missing_start(self):
        return [freq for freq in self._start if not self._is_solved(freq)]

    # ------------------------------------------------------------------ assessment

    def _interpolants(self, points=slice(None)):
        """The family of interpolants through the selected solved points; smaller for large models, whose
        eigenvalue problems would take too long."""
        x = self.freqs[points] / self._top
        order = len(x) * self.n_ports
        n_members = 6 if order <= 120 else 3 if order <= 250 else 2
        return [LoewnerModel(x, self.S[points], delay) for delay in DELAYS[:n_members]]

    def _prediction_miss(self):
        """Largest error of a prediction at points that it did not know."""
        x = self.freqs / self._top
        if self._previous is not None:
            family, known = self._previous
            new = np.nonzero(~np.isin(self.freqs, known))[0]
            predicted = _mean([model(x[new]) for model in family[:N_MEAN]])
            return abs(predicted - self.S[new]).max()
        if len(x) <= 3:
            return np.inf
        # first round: leave out the inner points one by one
        everything = np.arange(len(x))
        misses = []
        for k in everything[1:-1]:
            family = self._interpolants(np.delete(everything, k))
            predicted = _mean([model(x[k:k + 1]) for model in family[:N_MEAN]])[0]
            misses.append(abs(predicted - self.S[k]).max())
        return max(misses)

    def _find_controls(self):
        """Grid indices in the middle of the longest gaps between solved points: as many as are still to be
        confirmed, or one if the longest gap is too long, else none."""
        lowest = self._y[0]
        x = self.freqs / self._top
        is_open = self._open()
        allowed = MAX_GAP.get(self.n_ports, MAX_GAP_MORE_PORTS) * (1 - lowest) / (len(x) - 1)
        ends = np.unique(np.r_[lowest, x[(x > lowest) & (x < 1)], 1])
        chosen = []
        while is_open.any():
            y = self._y[is_open]
            length, middle = max((v - u, (u + v) / 2) for u, v in zip(ends, ends[1:]) if np.any((y > u) & (y < v)))
            if len(chosen) >= CONTROLS - self._confirmed and (chosen or length <= allowed):
                break
            i = int(np.argmin(abs(self._y - middle) + 9 * ~is_open))  # + 9: never a solved point
            chosen.append(i)
            is_open[i] = False
            ends = np.unique(np.r_[ends, self._y[i]])
        return chosen

    def _assess(self):
        """Build the family for the present points, estimate the error and decide whether to stop."""
        if self._family is not None:
            return
        family = self._family = self._interpolants()
        samples = [model(self._y) for model in family]
        is_open = self._open()
        mean = _mean(samples)
        self._spread = np.max([abs(sample - mean).max((1, 2)) for sample in samples], 0) * is_open
        miss = self._prediction_miss()

        # properties of the data that the result must keep: passivity (but for rounding errors), reciprocity
        gain = np.linalg.svd(self.S, compute_uv=False).max()
        self._gain_limit = max(1.0, gain) if gain < 1 + self.accuracy else np.inf
        self._reciprocal = abs(self.S - self.S.transpose(0, 2, 1)).max() < 0.1 * self.accuracy
        excess_gain = np.linalg.svd(mean, compute_uv=False).max() - self._gain_limit

        # normal estimate: the worst of all indicators
        spurious = max(model.spurious(self._y) for model in family)
        self._error = float(max(self._spread.max(), miss / 3, 0.3 * spurious, excess_gain))
        self._combine = _mean

        # Single members with spurious poles spoil the spread. Two good predictions in a row count more then,
        # together with the typical (not the largest) distance of the members from their median.
        median = _median(samples)
        deviation = np.sort([abs(sample - median).max() for sample in samples])[len(samples) // 2]
        misses = [entry.miss for entry in self.history[-3:]] + [miss]
        errors = [entry.error for entry in self.history]
        if len(misses) > 2 and len(errors) > 1:
            robust = max(2 * deviation, *(PREDICTION_FACTOR * value for value in misses[-2:]))
            if robust < self._error < 1e3 * self.accuracy:
                self._error = float(robust)
                self._combine = _median
        if not is_open.any():
            self._error = 0.0

        self.history.append(Round(len(self.freqs), float(self._spread.max()), float(miss), self._error))
        self._previous = family, self.freqs
        errors.append(self._error)

        self._reason = self._stop_reason(errors, is_open)
        if miss > self.accuracy:
            self._confirmed = 0
        else:
            self._confirmed += int(np.isin(self._controls, np.nonzero(~is_open)[0]).sum())
        self._controls = []
        if self._reason == "accuracy":
            # The family says little about a long gap (narrow resonance inside): look there first.
            self._controls = self._find_controls()
            if self._controls:
                self._reason = "" if len(self.freqs) < self.max_points else "max_points"
        if self._reason in ("noise", "max_points") and min(errors) < 10 * self.accuracy:
            self._error = float(max(2 * deviation, *misses[-3:]))
            self._combine = _median

    def _stop_reason(self, errors, is_open):
        """Why the sweep may end now, from the error estimates of all rounds; "" = it may not."""
        if not is_open.any():
            return "grid"
        if self._error < self.accuracy:
            return "accuracy"
        if len(self.freqs) >= self.max_points:
            return "max_points"
        # The last four rounds have brought no clear progress, and the scatter of the data can be the reason.
        near_scatter = min(errors) < NOISE_FACTOR * self._scatter
        if len(errors) > 5 and near_scatter and min(errors[-4:]) > 0.6 * min(errors[:-4]):
            return "noise"
        return ""

    # ------------------------------------------------------------------ results

    @property
    def reason(self):
        """Why the sweep is finished: "accuracy" (reached), "noise" (the data allow no better), "max_points",
        "grid" (every grid point solved), or "" (not finished)."""
        if self._missing_start():
            return ""
        self._assess()
        return self._reason

    @property
    def done(self):
        """True when no further frequency is needed."""
        return bool(self.reason)

    @property
    def error(self):
        """Estimated largest error of any entry of S on the grid; infinite until the start points are in."""
        if self._missing_start():
            return np.inf
        self._assess()
        return self._error

    def next(self):
        """The next frequencies in Hz: first all missing start points, then up to `at_once` places with the
        largest spread and some distance from each other (fewer if more would bring nothing), at the end the
        control points."""
        missing = self._missing_start()
        if missing:
            return missing
        self._assess()
        is_open = self._open()
        n = min(self.at_once, self.max_points - len(self.freqs))
        if self._controls:
            return [float(self.grid[i]) for i in self._controls[:n]]
        weight = (self._spread + 1e-15) * is_open
        # A chosen point lowers the spread around it: damp the weight within about a mean point distance.
        width = 0.7 * (1 - self._y[0]) / len(self.freqs)
        chosen = []
        for _ in range(min(n, int(is_open.sum()))):
            if chosen and weight.max() < WORTHWHILE * self.accuracy:
                break  # nothing left to gain elsewhere: rather fewer points and all threads on one of them
            i = int(weight.argmax())
            chosen.append(float(self.grid[i]))
            distance2 = (self._y - self._y[i]) ** 2
            weight = weight * distance2 / (distance2 + width * width)
        return chosen

    def values(self, grid=None):
        """S (len(grid), N, N) at the frequencies `grid` in Hz (default: the grid of the sweep), made
        reciprocal and passive if the data are."""
        self._assess()
        y = np.atleast_1d(self.grid if grid is None else np.asarray(grid, float)) / self._top
        S = self._combine([model(y) for model in self._family])
        if self._reciprocal:
            S = (S + S.transpose(0, 2, 1)) / 2
        # clip singular values above those of passive data
        U, sigma, V = np.linalg.svd(S)
        clip = sigma[:, 0] > self._gain_limit
        S[clip] = (U[clip] * np.minimum(sigma[clip], self._gain_limit)[:, None]) @ V[clip]
        return S
