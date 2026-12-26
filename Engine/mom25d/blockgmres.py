"""Preconditioned block GMRES: all right-hand sides (ports) share one Krylov space.

Ports that couple need fewer steps together than one by one, and the products with several vectors cost much less than as
many single ones (sparse products and triangular solves reuse the matrix entries they read).
"""

import numpy as np


def _orthonormal(W, drop):
    """W = Q R with nearly dependent directions left out. Q (N, r), R (r, k)."""
    n = np.linalg.norm(W, axis=0)
    if not n.max() > 0:
        return W[:, :0], np.zeros((0, W.shape[1]), complex)
    Q, R = np.linalg.qr(W)
    U, s, Vh = np.linalg.svd(R)
    r = int(np.sum(s > drop * s[0]))
    return Q @ U[:, :r], s[:r, None] * Vh[:r]


def block_gmres(matvec, B, prec, rtol=1e-6, maxiter=600, basis=1600):
    """Solve A X = B, B (N, p). Stops when every column has |prec(b - A x)| <= rtol |prec(b)| and |b - A x| <= rtol |b|.

    maxiter: block steps in total; basis: vectors kept before a restart.
    Returns X, true relative residuals (p,), steps per column."""
    B = np.asarray(B, complex)
    p = B.shape[1]
    bn = np.linalg.norm(B, axis=0)
    bn[bn == 0] = 1
    X, R = np.zeros_like(B), B
    Mb = prec(np.asfortranarray(B))
    mn = np.linalg.norm(Mb, axis=0)
    mn[mn == 0] = 1
    its, steps, ptol, last, cycles = np.zeros(p, int), 0, rtol, None, 0
    Z = Mb
    while True:
        res = np.linalg.norm(R, axis=0) / bn
        if np.all(res <= rtol) or steps >= maxiter:
            break
        if last is not None:
            # stalled; not judged after the first cycle, which stops at |prec(r)|: |r| may hardly have dropped by then where
            # prec damps most of it (0.64 at |prec(r)| 4e-7), and the tighter ptol of the next cycle brings it down
            if cycles > 1 and np.all(res > 0.5 * last):
                break
            ptol = max(1e-14, ptol * 0.5 * min(1.0, rtol / res.max()))
        last = res
        scale = np.linalg.norm(Z, axis=0)
        scale[scale == 0] = 1
        V, G = _orthonormal(Z / scale, 1e-12)
        blocks, n = [V], V.shape[1]
        # H = Qh^H [Rh; 0]: the unitary Qh grows with the basis, G holds Qh times the right-hand sides
        Qh, Rh, ncol = np.eye(n, dtype=complex), np.zeros((n, 0), complex), 0
        while steps < maxiter and n < basis and blocks[-1].shape[1]:
            W = prec(np.asfortranarray(matvec(blocks[-1])))
            wn = np.linalg.norm(W, axis=0).max()
            h = np.zeros((n, W.shape[1]), complex)
            for _ in range(2):
                a = 0
                for Q in blocks:
                    c = Q.conj().T @ W
                    W = W - Q @ c
                    h[a:a + Q.shape[1]] += c
                    a += Q.shape[1]
            Q, r = _orthonormal(W, 1e-12)
            if r.shape[0] and np.linalg.norm(r) < 1e-13 * wn:
                Q, r = Q[:, :0], r[:0]
            k, m = r.shape[0], h.shape[1]
            Qh = np.block([[Qh, np.zeros((n, k))], [np.zeros((k, n)), np.eye(k)]])
            G = np.r_[G, np.zeros((k, p))]
            h = Qh @ np.r_[h, r]
            Rh = np.r_[Rh, np.zeros((k, ncol))]
            q, t = np.linalg.qr(h[ncol:], mode="complete")
            h[ncol:] = t
            Qh[ncol:], G[ncol:] = q.conj().T @ Qh[ncol:], q.conj().T @ G[ncol:]
            Rh = np.c_[Rh, h]
            ncol += m
            n += k
            blocks.append(Q)
            steps += 1
            pr = np.linalg.norm(G[ncol:], axis=0) * scale / mn
            its[pr > ptol] = steps
            if np.all(pr <= ptol):
                break
        y = np.linalg.lstsq(Rh[:ncol], G[:ncol], rcond=1e-14)[0] * scale
        a = 0
        for Q in blocks:
            if a < ncol:
                X = X + Q @ y[a:a + Q.shape[1]]
            a += Q.shape[1]
        cycles += 1
        R = B - matvec(X)
        Z = prec(np.asfortranarray(R))
    return X, res, np.minimum(its + 1, max(steps, 1))
