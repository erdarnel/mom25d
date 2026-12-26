"""Near couplings of the FFT operator interpolated over frequency (decision 62).

The exact integrals between neighbouring triangles take a quarter of the time of a frequency, yet at those distances (a few mm)
the kernels hardly change with frequency: a polynomial through 6 fills covers 2-32 GHz to 1e-4. The integrals are linear in the
kernels gA and gV, so the kernels alone tell how good the interpolation is: at every frequency they are known exactly, and are
compared, at distances up to the reach of the near pairs, with the same polynomial through the kernels of the stored fills.
Within TOL the stored fills are used, else the frequency is filled exactly and stored as well.

gA and gV are interpolated apart (the magnetic part is near / omega, the charge part K): a loop current keeps no charge.
"""

from math import factorial

import numpy as np

from .backref import BackRef
from .constants import C0
from .freqinterp import _available_memory


class NearInterp:
    op = BackRef()
    TOL = 1e-4  # largest error of 4 pi r g(r), g = gA or gV (0: always fill). |dS| comes out about as large or less
    START = 0.02  # fills at the start of a sweep: as many as bring 2 (x/2)^n / n!, x = k reach over half the band, below this
    MAX_NODES = 8  # nearest fills used for one frequency
    MEMORY = 0.3  # part of the available memory the stored fills may take

    def __init__(self, op):
        self.op, self.fills = op, {}  # freq: (near / omega, K, kernels)
        i = np.repeat(np.arange(op.nb), np.diff(op._near_ptr))
        d = max((np.linalg.norm(op.bpos[i[k:k + 10**6]] - op.bpos[op._near_ind[k:k + 10**6]], axis=1).max()
                 for k in range(0, i.size, 10**6)), default=0.0)
        self.r = np.geomspace(op.bsize.min() / 20, d + 2 * op.bsize.max(), 40)
        self.count = [0, 0]  # fills, interpolated
        self.plan = None  # frequencies to come, () if not known; None: too few to store fills for

    def kernels(self, greens):
        n, out = len(self.op.solver.mesh.layer_names), []
        for i in range(n):
            for j in range(i, n):
                p = greens.pair(i, j)
                if not getattr(p, "zero", False):
                    out.append([4 * np.pi * self.r * p.gA(self.r), 4 * np.pi * self.r * p.gV(self.r)])
        return np.array(out)

    def room(self):
        """How many more fills may be stored."""
        size, n = 8 * (self.op._near_ind.size + self.op._K[1].size), len(self.fills)
        return int(self.MEMORY * (_available_memory() + size * n) / size) - n

    def _fill(self, greens, store=True):
        near, K = self.op._near_fill(greens)
        self.count[0] += 1
        if store and self.room() > 0:
            self.fills[greens.freq] = (near / greens.omega).astype(np.complex64), K.astype(np.complex64), self.kernels(greens)
        return near, K

    def start(self, freqs):
        """Fill at a few of the sweep's frequencies, close together at the ends of the band."""
        f = np.unique(freqs)
        k = np.pi * (f[-1] - f[0]) / C0 * np.sqrt(max(np.real(d.eps_r) for d in self.op.solver.stack.layers))
        n = next(n for n in range(3, 99) if 2 * (k * self.r[-1] / 2) ** n / factorial(n) < self.START or n == self.MAX_NODES)
        if n > self.room() + len(self.fills):
            return  # fills that cannot be kept would be lost time
        x = 0.5 * (f[0] + f[-1]) - 0.5 * (f[-1] - f[0]) * np.cos(np.pi * np.arange(n) / (n - 1))
        for k in np.unique([np.abs(f - y).argmin() for y in x]):
            if f[k] not in self.fills:
                self._fill(self.op.solver.greens(f[k]))

    def weights(self, f):
        """The fills to use at f and their Lagrange weights."""
        fs = sorted(self.fills, key=lambda x: abs(x - f))[:self.MAX_NODES]
        return fs, [np.prod([(f - y) / (x - y) for y in fs if y != x]) for x in fs]

    def __call__(self, greens):
        """(near, K) of HOperator._near_fill at greens' frequency."""
        if self.TOL <= 0:
            return self._fill(greens, store=False)
        if self.plan is not None and len(self.plan):
            plan, self.plan = self.plan, ()
            self.start(plan)
        if self.fills:
            fs, w = self.weights(greens.freq)
            if np.abs(sum(a * self.fills[x][2] for a, x in zip(w, fs)) - self.kernels(greens)).max() <= self.TOL:
                self.count[1] += greens.freq not in self.fills
                near, K = (np.zeros(self.fills[fs[0]][k].size, complex) for k in (0, 1))
                for a, x in zip(w, fs):
                    if a:
                        near += a * greens.omega * self.fills[x][0]
                        K += a * self.fills[x][1]
                return near, K
        return self._fill(greens, store=self.plan is not None)
