"""Adaptive frequency sweep: solve a few frequencies, fit a rational function through S, add points until it predicts them.

S(f) of a passive layout is close to a rational function with poles shared by all entries, so it is fitted by the AAA
algorithm (Nakatsukasa, Sete, Trefethen 2018) in its set-valued form: one barycentric denominator for all entries. S(-f) =
S(f)* doubles the data. Every new frequency is first predicted, then solved: the reported error is that difference, at
points chosen where two successive fits disagree most (or, once they agree, in the widest gap). Solved points are returned as
solved.

A resonance much narrower than the spacing of the solved points can be missed as long as nothing next to it hints at it, as in
any adaptive sweep: look at `solved` and give `start` points for high-Q structures.
"""

import numpy as np


class RationalFit:
    """Set-valued AAA fit of Y (n, m) at frequencies f > 0, to a maximum error tol."""

    def __init__(self, f, Y, tol):
        f, Y = np.asarray(f, float), np.asarray(Y, complex)
        self.scale = f.max()
        z, D = np.r_[f, -f] / self.scale, np.r_[Y, Y.conj()]
        n = len(f)
        R, sup, best = np.broadcast_to(D.mean(0), D.shape), [], None
        for _ in range(max(1, n - 1)):
            e = np.abs(D - R).max(1)[:n]
            e[sup] = -1
            sup.append(int(np.argmax(e)))
            s = np.r_[sup, np.array(sup) + n]
            r = np.setdiff1d(np.arange(2 * n), s)
            if not r.size:
                break
            C = 1 / (z[r, None] - z[s])
            A = (C[:, None, :] * (D[r][:, :, None] - D[s].T[None])).reshape(-1, s.size)
            if A.shape[0] > A.shape[1]:
                A = np.linalg.qr(A, mode="r")
            w = np.linalg.svd(A)[2][-1].conj()
            R = D.copy()
            with np.errstate(all="ignore"):
                R[r] = (C @ (w[:, None] * D[s])) / (C @ w)[:, None]
            err = np.abs(R - D).max()
            if not np.isfinite(err):
                break
            if best is None or err < best[0]:
                best = (err, z[s], D[s], w)
            if err < tol:
                break
        if best is None:  # one frequency
            best = (np.inf, z[[0, n]], D[[0, n]], np.array([1.0, 1.0]))
        self.error, self.zs, self.Ys, self.w = best

    def __call__(self, f):
        z = np.atleast_1d(np.asarray(f, float)) / self.scale
        d = z[:, None] - self.zs
        hit = np.abs(d) < 1e-13
        C = 1 / np.where(hit, 1, d)
        Y = (C @ (self.w[:, None] * self.Ys)) / (C @ self.w)[:, None]
        i, k = np.nonzero(hit)
        Y[i] = self.Ys[k]
        return Y


def first_points(freqs, n):
    """n indices spread evenly in frequency over the sorted array freqs, ends included."""
    t = np.linspace(freqs[0], freqs[-1], n)
    return np.unique(np.abs(freqs[None] - t[:, None]).argmin(1))


def clip_gain(S, gain, tol):
    """Singular values of S (n, P, P) above those of passive data cut off, in place.

    gain : largest singular value of the solutions themselves, one frequency at a time. If it shows no gain, one in S
    comes from the fits over frequency, of the ports' line data (up to 1e-3 at the ends of the band) or of S (up to
    tol). S has to be referenced to real impedances; then it is passive for all others too. With a gain of more than
    tol in the solutions, e.g. of an amplifier in the model, nothing is done."""
    if not S.shape[1] or gain > 1 + tol or not np.isfinite(S).all():
        return S
    limit = max(1 - 1e-9, gain)
    U, s, V = np.linalg.svd(S)
    clip = s[:, 0] > limit
    S[clip] = (U[clip] * np.minimum(s[clip], limit)[:, None]) @ V[clip]
    return S


def adaptive(freqs, solve, start=7, tol=1e-3, fit_tol=3e-5, max_points=None, report=None, confirm=2):
    """Values at freqs (n, sorted) from a few solved frequencies.

    solve : list of new indices -> values (k, m) at all indices solved so far, in the order they were asked for (earlier
            values may change a little, e.g. when smooth port data are refitted).
    start : number of first points, or their indices.
    fit_tol : error of the fit at the solved points; close to the noise of the solver, not to tol: with 0.1 tol a narrow
              resonance (Q ~ 100) that shows between the points only by its tail was fitted away in 2 of 10 trials at tol = 1e-2.
    confirm : this many predictions in a row must be better than tol before the sweep ends.
    Returns (Y (n, m), solved mask, last prediction error, converged)."""
    n = len(freqs)
    max_points = min(n, max_points or n)
    first = list(first_points(freqs, min(start, n))) if np.ndim(start) == 0 else [int(i) for i in np.unique(start)]
    todo = [int(i) for i in first]
    idx, fit, good, err = [], None, 0, np.inf
    while True:
        idx += todo
        val = np.asarray(solve(todo), complex)
        if fit is not None:  # one new point: how well was it predicted?
            err = float(np.abs(fit[idx[-1]] - val[-1]).max())
            good = good + 1 if err < tol else 0
        k = np.argsort(idx)
        prev, fit = fit, RationalFit(freqs[np.array(idx)[k]], val[k], fit_tol)(freqs)
        if prev is None:  # disagreement with the fit through every other first point
            k = k[::2]
            prev = RationalFit(freqs[np.array(idx)[k]], val[k], fit_tol)(freqs)
        diff = np.nan_to_num(np.abs(fit - prev).max(1), nan=1e9, posinf=1e9)
        diff[idx] = 0
        done = good >= confirm and diff.max() < tol
        if report:
            report(idx, err, float(diff.max()))
        if done or len(idx) >= max_points:
            break
        if diff.max() < tol:  # the fits agree: test them where the solved points are farthest apart
            diff = np.abs(freqs[:, None] - freqs[np.array(idx)]).min(1)
        todo = [int(np.argmax(diff))]
    fit[idx] = val
    solved = np.zeros(n, bool)
    solved[idx] = True
    return fit, solved, err, bool(done or solved.all())
