"""Blocks of the plane openings from a few fills over frequency (decision 100).

Filling the openings' own block and their coupling to the metal takes most of the time of a frequency. The integrals are linear in
the kernels: g_e and g_q (magnetic currents among themselves) and h_a, h_s (metal to opening). If the kernels at one frequency are a
sum of those at stored frequencies, with the same weights at all distances, then so are the blocks. The weights come from a least
squares fit of the kernels, which are computed at every frequency, and its residual is the error: above TOL the frequency is filled,
and stored as well. No assumption on how the kernels depend on frequency (they go as Hankel functions between two planes, over many
wavelengths in a large opening).

Kept apart, each with its own weights: the part with g_e, the charge integrals <1_T, g_q 1_T'> over pairs of triangles (a loop of
magnetic current keeps no charge, however the weights are rounded), and the coupling. The first two are
stored as triangles in single precision.
"""

import numpy as np
from scipy.special import hankel2

from . import _fast
from .backref import BackRef
from .constants import C0, EPS0, MU0
from .freqinterp import _available_memory


class OpeningInterp:
    model = BackRef()
    TOL = 1e-5  # largest error of the kernels, relative to their size at the same or a smaller distance (0: always fill)
    MIN = 8  # frequencies in a sweep from which on fills are stored
    MEMORY = 0.3  # part of the available memory the stored fills may take
    STATIC = 3e-3  # smallest scale of the coupling's kernels: the tables are good to about 1e-7
    LOW = 1e-5  # (k d)^2, d the smallest distance from metal to an opening, below which every frequency is filled
    CANDIDATES = 24  # frequencies of a sweep among which those to be filled are chosen

    def __init__(self, model):
        self.model = model
        self.fills = {}  # freq: (kernels, g_e part, charge integrals, data of the coupling)
        self.keys = None  # places of the coupling's entries, row * columns + column
        self.plan = None  # frequencies to come, () if not known; None: too few to store fills for
        self.off = False  # every frequency filled
        self.count = [0, 0]  # fills, frequencies made from them
        self.todo = np.zeros(0)  # frequencies of the sweep that the fills were not chosen for
        self._cache = {}
        rho = model.solver.rho_max
        size = min(float(g["tri"][4].min()) for g in model.groups)
        st, z = model.solver.stack, model.solver.stack.level_z
        d = min([abs(z(n) - z(g[p])) for g in model.groups for s, p in (("up", "hi"), ("dn", "lo")) for n in g["levels"][s]] or [min(q.t for q in st.layers)])
        self.f_low = np.sqrt(self.LOW / max(np.real(q.eps_r) for q in st.layers)) * C0 / (2 * np.pi * d)
        self.r = np.unique(np.r_[np.geomspace(size / 20, rho, 60), np.linspace(0, rho, 121)[1:]])

    # ---------------------------------------------------------------- kernels
    def kernels(self, freq):
        """((ApertureKernels of every group, pairs), three vectors of kernel values, their scales) at freq."""
        if freq not in self._cache:
            Ks, pairs = self.model._kernels(freq)
            r, ge, gq, we, wq = self.r, [], [], [], []
            own = {i: [np.abs(4 * np.pi * r * g(r)) for g in (pairs[i, i].gA, pairs[i, i].gV)] for i, j in pairs if i == j}
            for (i, j), p in pairs.items():
                for out, w, g, o in ((ge, we, p.gA, own[i][0]), (gq, wq, p.gV, own[i][1])):
                    out.append(4 * np.pi * r * g(r))
                    w.append(np.maximum.accumulate(o))
            # Coupling: a loop of magnetic current only sees displacement current, what is left of h beyond its static part,
            # so that needs its own relative accuracy at low frequency: errors count per (k r)^2, and f^2 is a row of its own.
            # The weights have to add up to 1 (static part, fields of vias).
            k_e = 2 * np.pi * freq / C0 * np.sqrt(max(np.real(d.eps_r) for d in Ks[0].stack.layers))
            low = np.clip((k_e * r) ** 2, self.STATIC, 1.0)
            h, wh = [np.ones(1), np.full(1, freq**2)], [np.full(1, self.STATIC), np.full(1, freq**2)]
            for K in Ks:
                sections = K.stack.via_sections(freq)
                for side in K.sides.values():
                    for k in side["kern"].values():
                        h += [2 * np.pi * (r**2 + k.dz**2) * a for a in k(r)]
                        wh += [low, low]
                    if self.model._vert:
                        for k in side["vkern"].values():
                            h.append(2 * np.pi * r * k(r))
                            wh.append(low * np.maximum(1.0, np.abs(h[-1])))
                    if "pieces" in side:
                        for x in 2 * np.pi * side["pieces"][0](r).T:
                            h.append(x)
                            wh.append(low * np.maximum(1.0, np.abs(x)))
                    k_tem = sections[side["section"]][2]
                    if k_tem is not None and self.model._vert:
                        h.append(0.5 * np.pi / 1j * k_tem * r * hankel2(1, k_tem * r))
                        wh.append(low * np.maximum(1.0, np.abs(h[-1])))
            v = [np.concatenate(x) for x in (ge, gq, h)]
            # the line data of feeds that are short against the wavelength magnify errors
            short = np.clip((k_e * r[-1] / (2 * np.pi)) ** 2, 0.1, 1.0)
            self._cache[freq] = (Ks, pairs), v, [short * np.concatenate(we), short * np.concatenate(wq), np.concatenate(wh)]
        return self._cache[freq]

    def taken(self, freq):
        """What ApertureModel._kernels gives, if it was computed to choose the fills, else None."""
        return self._cache.pop(freq, [None])[0]

    def fit(self, freq, stored):
        """(largest error, weights of the three parts) of the kernels at freq as sums of the vectors `stored`."""
        _, v, scale = self.kernels(freq)
        err, ws = 0.0, []
        for k in range(3):
            G = np.stack([s[k] for s in stored], 1) / scale[k][:, None]
            b = v[k] / scale[k]
            w = np.linalg.lstsq(G, b, rcond=1e-9)[0]
            err = max(err, np.abs(G @ w - b).max())
            ws.append(w)
        return err, ws

    # ------------------------------------------------------------------ fills
    def room(self):
        """How many more fills may be stored."""
        n, nt = self.model.n, self.model.all.verts.shape[0]
        nb = self.keys.size if self.keys is not None else n * self.model.n_rows
        size = 4 * (n * (n + 1) + nt * (nt + 1)) + 16 * nb
        return int(self.MEMORY * (_available_memory() + size * len(self.fills)) / size) - len(self.fills)

    def _choose(self, freqs):
        """Frequencies to be filled so that all fills span the kernels at freqs (tried at CANDIDATES of them), always the one with
        the largest error next."""
        f = np.asarray(freqs)
        x = 0.5 - 0.5 * np.cos(np.pi * np.arange(self.CANDIDATES) / (self.CANDIDATES - 1))
        cand = f if f.size <= self.CANDIDATES else f[np.unique(np.round(x * (f.size - 1)).astype(int))]
        out = [] if self.fills else [float(cand[-1])]
        while len(out) < len(cand):
            have = [s[0] for s in self.fills.values()] + [self.kernels(x)[1] for x in out]
            err = [self.fit(q, have)[0] for q in cand]
            if max(err) <= 0.7 * self.TOL:
                break
            out.append(float(cand[int(np.argmax(err))]))
        return out

    def start(self, freqs):
        """Fill at a few of the sweep's frequencies; the upper part of a band that needs more fills than there is room for later."""
        freqs, self.todo = np.unique(freqs), np.zeros(0)
        freqs = freqs[freqs >= self.f_low]
        while freqs.size >= self.MIN and self.room() + len(self.fills) > 2:
            f = self._choose(freqs)
            if len(f) <= self.room():
                if len(f) <= 0.75 * freqs.size:
                    for x in f:
                        self._fill(x)
                    return
                break
            half = freqs.size // 2
            freqs, self.todo = freqs[:half], np.r_[freqs[half:], self.todo]
        self.plan = None  # no gain, or no room

    def _fill(self, freq, store=True):
        (Ks, pairs), v, _ = self.kernels(freq)
        mod = self.model
        nt = mod.all.verts.shape[0]
        store = store and self.room() > 0
        ch = np.zeros((nt, nt), complex) if store else None
        Y, B = mod._fill(freq, Ks, pairs, ch)
        self.count[0] += 1
        if store:
            ch = 0.5 * (ch + ch.T)
            A = -(MU0 / EPS0) * Y  # the g_e part is what the charges leave
            _fast.add_charges(A, ch, *mod._charge_places(), -1 / (2j * np.pi * freq * EPS0))
            self.fills[freq] = v, _fast.pack(A), _fast.pack(ch), self._stored(B)
        return Y, B

    def _stored(self, B):
        """Data of the coupling B at self.keys, which grow if B has entries elsewhere."""
        B.sort_indices()
        keys = np.repeat(np.arange(B.shape[0]), np.diff(B.indptr)) * B.shape[1] + B.indices
        old = self.keys
        if old is not None and old.size == keys.size and np.array_equal(old, keys):
            return B.data
        self.keys = keys if old is None else np.union1d(old, keys)
        for f, (v, A, K, d) in list(self.fills.items()):
            e = np.zeros(self.keys.size, complex)
            e[np.searchsorted(self.keys, old)] = d
            self.fills[f] = v, A, K, e
        self._ptr = np.searchsorted(self.keys, np.arange(B.shape[0] + 1) * B.shape[1]).astype(np.int32)
        self._ind = (self.keys % B.shape[1]).astype(np.int32)
        if self.keys.size == keys.size:
            return B.data
        d = np.zeros(self.keys.size, complex)
        d[np.searchsorted(self.keys, keys)] = B.data
        return d

    def __call__(self, freq):
        """(Y, B) of ApertureModel._fill at freq, from stored fills or filled."""
        if self.plan is not None and len(self.plan):
            plan, self.plan = self.plan, ()
            self.start(plan)
        if self.fills and freq >= self.f_low:
            err, w = self.fit(freq, [s[0] for s in self.fills.values()])
            if err > self.TOL and freq in self.todo:  # the next part of the band
                self.fills.clear()
                self.start(self.todo[self.todo >= freq])
                if self.fills:
                    err, w = self.fit(freq, [s[0] for s in self.fills.values()])
            if err <= self.TOL:
                return self._sum(freq, w)
        out = self._fill(freq, store=self.plan is not None and freq >= self.f_low)
        self._cache.pop(freq, None)
        return out

    def _sum(self, freq, w):
        import scipy.sparse as sp

        mod, n, nt = self.model, self.model.n, self.model.all.verts.shape[0]
        self.count[1] += freq not in self.fills
        self._cache.pop(freq, None)
        Y, K, d = np.zeros((n, n), complex), np.zeros((nt, nt), complex), np.zeros(self.keys.size, complex)
        for (_, A, ch, b), we, wq, wb in zip(self.fills.values(), *w):
            _fast.add_packed(Y, A, complex(we))
            _fast.add_packed(K, ch, complex(wq))
            _fast.add_scaled(d, b, complex(wb))
        _fast.mirror(K)
        _fast.add_charges(Y, K, *mod._charge_places(), 1 / (2j * np.pi * freq * EPS0))
        _fast.mirror(Y, -EPS0 / MU0)
        return Y, sp.csr_matrix((d, self._ind, self._ptr), shape=(mod.n_rows, n))
