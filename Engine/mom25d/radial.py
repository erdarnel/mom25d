"""Sums over a Sommerfeld path, F(d) = sum_k J_m(k d) W(k), for many distances d: the fields of antipads at traces, vias and other antipads (decision 109).

They are needed up to the edge of the board: a line sees the potential of the opening at the place where the coupling is cut off as a voltage in series.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from .bessel import j0, j1, jv


def radii(b, rmax, k):
    """Distances for a spline from 0 to beyond rmax: steps of b / 45 up to 2 b, then 4 % of r, at most a quarter of 1 / k (k: largest wavenumber)."""
    r, step = 2 * b, 0.25 / k
    out = [np.linspace(0, r, 90)]
    if rmax > r:
        knee = max(step / 0.04, r)  # from here on equal steps
        end = min(knee, rmax)
        if end > r:
            out.append(np.geomspace(r, end, max(int(np.ceil(np.log(end / r) / 0.04)), 4) + 1)[1:])
        if rmax > knee:
            out.append(np.linspace(knee, rmax, max(int(np.ceil((rmax - knee) / step)), 3) + 1)[1:])
    return np.concatenate(out)


def hankel_sum(m, d, kr, W):
    """(d.size, rows) of sum_k J_m(kr d) W (rows, K); kr complex on the first part of the path, real beyond."""
    d = np.asarray(d, float)
    amp = np.abs(W).max(0)
    keep = amp > 1e-16 * amp.max() if amp.size else amp > 0
    kr, W = kr[keep], W[:, keep]
    cp = kr.imag != 0
    out = np.zeros((d.size, len(W)), complex)
    J = {0: j0, 1: j1}.get(m, lambda x: jv(m, x))
    n = max(1, int(8e6 // max(kr.size, 1)))
    for s in range(0, d.size, n):
        q = slice(s, s + n)
        if cp.any():
            out[q] += jv(m, np.multiply.outer(d[q], kr[cp])) @ W[:, cp].T
        if not cp.all():
            out[q] += J(np.multiply.outer(d[q], kr[~cp].real)) @ W[:, ~cp].T
    return out


class Radial:
    """F(d), (d.size, rows), at any distances: summed for each of them while they are few, else from a spline beyond 2 b."""

    def __init__(self, m, kr, W, b, k):
        self.m, self.kr, self.W, self.b, self.k = m, kr, W, b, k
        self.known, self.spline, self.reach = {}, None, 0.0

    def __call__(self, d):
        d = np.atleast_1d(np.round(np.asarray(d, float), 12))
        u, back = np.unique(d, return_inverse=True)
        out = np.empty((u.size, len(self.W)), complex)
        far = u > 2 * self.b
        if far.any() and u[-1] > self.reach:
            grid = radii(self.b, 1.01 * u[-1], self.k)
            if far.sum() > grid.size:
                self.spline, self.reach = CubicSpline(grid, hankel_sum(self.m, grid, self.kr, self.W), axis=0), 1.01 * u[-1]
        far &= u <= self.reach
        if far.any():
            out[far] = self.spline(u[far])
        new = np.array([x for x in u[~far] if x not in self.known])
        if new.size:
            self.known.update(zip(new, hankel_sum(self.m, new, self.kr, self.W)))
        for i in np.nonzero(~far)[0]:
            out[i] = self.known[u[i]]
        return out[back.reshape(-1)]
