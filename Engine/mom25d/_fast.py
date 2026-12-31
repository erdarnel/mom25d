"""Compiled (numba) kernels for the matrix fill.

Optional: without numba (or with MOM25D_NUMBA=0) the numpy code paths in
solver.py / hmatrix.py are used; both give the same Z to ~1e-15 relative
(only the summation order differs).

The kernels fuse what the numpy path does with large temporaries: source
point distances, the cubic-spline lookup of the smooth kernel parts, the
inner (source) quadrature, the outer (test) quadrature and the RWG
coefficients, for one block of test triangles against one group of source
triangles. The spline is evaluated exactly as scipy's PPoly does (interval
by binary search, then sum c[3-k] dx^k).

MOM25D_THREADS sets numba's thread count (default 8).
"""

import os

import numpy as np

ENABLED = False
if os.environ.get("MOM25D_NUMBA", "1") != "0":
    try:
        import numba as nb

        # numba's TBB layer refuses older TBB installs with a warning; prefer OpenMP
        nb.config.THREADING_LAYER_PRIORITY = ["omp", "workqueue", "tbb"]
        ENABLED = True
    except ImportError:  # pragma: no cover - numba is optional
        pass

FOUR_PI = 4 * np.pi


def spline_data(pair):
    """(x, c) of a kernel pair's cubic spline of the smooth parts [S_A, S_V]
    (c: (4, n-1, 2) complex), cached on the pair. None for zero pairs."""
    if getattr(pair, "zero", False):
        return None
    d = getattr(pair, "_fast_spl", None)
    if d is None:
        spl = pair._spl
        d = (np.ascontiguousarray(spl.x, float), np.ascontiguousarray(spl.c, complex))
        pair._fast_spl = d
    return d


if ENABLED:
    # all 22 (hyper)threads of the WSL box were 2x slower than 4-16
    nb.set_num_threads(min(int(os.environ.get("MOM25D_THREADS", 8)), nb.config.NUMBA_NUM_THREADS))

    @nb.njit(parallel=True, cache=True, error_model="numpy")
    def potential_integrals(V, r, d):
        """integrals.potential_integrals, compiled."""
        N, K, d2 = V.shape[0], r.shape[0], d * d
        I0, I1 = np.empty((N, K)), np.empty((N, K, 2))
        for n in nb.prange(N):
            for k in range(K):
                s0 = sx = sy = 0.0
                for i in range(3):
                    p, q = (i + 1) % 3, (i + 2) % 3
                    ax, ay = V[n, p, 0] - r[k, 0], V[n, p, 1] - r[k, 1]
                    bx, by = V[n, q, 0] - r[k, 0], V[n, q, 1] - r[k, 1]
                    lx, ly = V[n, q, 0] - V[n, p, 0], V[n, q, 1] - V[n, p, 1]
                    ln = np.sqrt(lx * lx + ly * ly)
                    lx, ly = lx / ln, ly / ln
                    lm, lp = ax * lx + ay * ly, bx * lx + by * ly
                    t = ax * ly - ay * lx  # signed distance to the edge line
                    Rm, Rp = np.sqrt(ax * ax + ay * ay + d2), np.sqrt(bx * bx + by * by + d2)
                    R02 = t * t + d2
                    lg = 0.0
                    if np.sqrt(R02) > 1e-12 * ln:
                        fp = Rp + lp if lp >= 0 else R02 / (Rp - lp)
                        fm = Rm + lm if lm >= 0 else R02 / (Rm - lm)
                        lg = np.log(fp / fm)
                    s0 += t * lg
                    if d:
                        s0 -= d * (np.arctan2(t * lp, R02 + d * Rp) - np.arctan2(t * lm, R02 + d * Rm))
                    f = 0.5 * (R02 * lg + lp * Rp - lm * Rm)
                    sx += ly * f
                    sy -= lx * f
                I0[n, k], I1[n, k, 0], I1[n, k, 1] = s0, sx, sy
        return I0, I1

    @nb.njit(cache=True, inline="always")
    def _interval(x, r):
        # scipy find_interval: x[i] <= r < x[i+1], clipped to the end intervals
        n = x.size
        if r < x[1]:
            return 0
        if r >= x[n - 2]:
            return n - 2
        lo, hi = 1, n - 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if r < x[mid]:
                hi = mid
            else:
                lo = mid
        return lo

    @nb.njit(cache=True, inline="always")
    def _spline2(x, c, r):
        i = _interval(x, r)
        dx = r - x[i]
        a = c[3, i, 0] + dx * 0.0
        v = c[3, i, 1] + dx * 0.0
        z = 1.0
        for k in range(1, 4):
            z = z * dx
            a = a + c[3 - k, i, 0] * z
            v = v + c[3 - k, i, 1] * z
        return a, v

    @nb.njit(cache=True, inline="always")
    def _spline1(x, c, r):
        i = _interval(x, r)
        dx = r - x[i]
        return c[3, i] + dx * (c[2, i] + dx * (c[1, i] + dx * c[0, i]))

    @nb.njit(parallel=True, cache=True)
    def group_vals(vals, IVout, sel, pts, w, Vs, cAs, cVs, static, S0, S1,
                   r, wo, Vt, cAt, cVt, x, c, kA, kV, dz, jwmu, inv_jwe):
        """Add the contributions of source triangles `sel` (local columns of
        vals) to vals[p, i, s, j] (test tri p of the block, test half-basis
        i, source tri s, source half-basis j) and IVout[p, s].

        pts, w (ns, L, 2) / (ns, L): source quadrature; Vs, cAs, cVs (ns, 3..):
        source vertices and RWG coefficients; static: S0 (ns, M), S1 (ns, M, 2)
        closed-form 1/R integrals (near sources) else full kernel by
        quadrature; r (M, 2) = test points (npb * K); wo (npb, K) weights."""
        npb, K = wo.shape
        ns, L = w.shape
        for s in nb.prange(ns):
            q = sel[s]
            for p in range(npb):
                IA = np.zeros((3, 3), np.complex128)
                IV = 0j
                for k in range(K):
                    m = p * K + k
                    rx, ry = r[m, 0], r[m, 1]
                    if static:
                        k0a = kA * S0[s, m]
                        k1x = kA * S1[s, m, 0]
                        k1y = kA * S1[s, m, 1]
                        k0v = kV * S0[s, m]
                    else:
                        k0a = 0j
                        k1x = 0j
                        k1y = 0j
                        k0v = 0j
                    for l in range(L):
                        px, py = pts[s, l, 0], pts[s, l, 1]
                        ddx, ddy = rx - px, ry - py
                        R = np.sqrt(ddx * ddx + ddy * ddy)
                        sa, sv = _spline2(x, c, R)
                        if not static:
                            if dz == 0.0:
                                inv = 1 / (FOUR_PI * R)
                            else:
                                inv = 1 / (FOUR_PI * np.sqrt(R * R + dz * dz))
                            sa = sa + kA * inv
                            sv = sv + kV * inv
                        wl = w[s, l]
                        saw = sa * wl
                        k0a += saw
                        k1x += saw * px
                        k1y += saw * py
                        k0v += sv * wl
                    wk = wo[p, k]
                    IV += wk * k0v
                    for i in range(3):
                        ax = wk * (rx - Vt[p, i, 0])
                        ay = wk * (ry - Vt[p, i, 1])
                        t1 = ax * k1x + ay * k1y
                        for j in range(3):
                            IA[i, j] += t1 - (ax * Vs[s, j, 0] + ay * Vs[s, j, 1]) * k0a
                IVout[p, q] = IV
                for i in range(3):
                    for j in range(3):
                        vals[p, i, q, j] = (jwmu * cAt[p, i] * cAs[s, j] * IA[i, j]
                                            + inv_jwe * cVt[p, i] * cVs[s, j] * IV)

    @nb.njit(cache=True)
    def scatter(Z, vals, rows, cols):
        """Z[rows[p, i], cols[s, j]] += vals[p, i, s, j] (index < 0: skipped)."""
        npb, _, ns, _ = vals.shape
        for p in range(npb):
            for i in range(3):
                a = rows[p, i]
                if a < 0:
                    continue
                for s in range(ns):
                    for j in range(3):
                        b = cols[s, j]
                        if b >= 0:
                            Z[a, b] += vals[p, i, s, j]

    @nb.njit(parallel=True, cache=True)
    def far_entries(out, ri, ci, Pr, Ur, Qr, Pc, Uc, Qc, x, c, kA, kV, dz, jwmu, inv_jwe):
        """out[ri[a], ci[b]] = jw mu sum U.U gA + 1/(jw eps) sum Q Q gV over
        the basis quadrature points (rows Pr/Ur/Qr, columns Pc/Uc/Qc)."""
        nr, kr = Qr.shape
        nc, kc = Qc.shape
        for ab in nb.prange(nr * nc):  # flat: ACA asks for single rows / columns
            a, b = ab // nc, ab % nc
            if True:
                za = 0j
                zv = 0j
                for k in range(kr):
                    for l in range(kc):
                        ddx = Pr[a, k, 0] - Pc[b, l, 0]
                        ddy = Pr[a, k, 1] - Pc[b, l, 1]
                        R = np.sqrt(ddx * ddx + ddy * ddy)
                        sa, sv = _spline2(x, c, R)
                        if dz == 0.0:
                            inv = 1 / (FOUR_PI * R)
                        else:
                            inv = 1 / (FOUR_PI * np.sqrt(R * R + dz * dz))
                        za += (Ur[a, k, 0] * Uc[b, l, 0] + Ur[a, k, 1] * Uc[b, l, 1]) * (sa + kA * inv)
                        zv += Qr[a, k] * Qc[b, l] * (sv + kV * inv)
                out[ri[a], ci[b]] = jwmu * za + inv_jwe * zv


_EMPTY_S0 = np.zeros((0, 0), complex)
_EMPTY_S1 = np.zeros((0, 0, 2), complex)


def chunk_vals(greens, lt, pb, r, groups, wo, V, cA, cV, src, omega, jwmu, inv_jwe):
    """vals (npb, 3, nS, 3) [Z entries per half-basis pair, already scaled]
    and IV (npb, nS) of test triangles pb against source triangles src
    (groups index into src), as the numpy path of assemble / HOperator."""
    npb, nS = pb.size, src.size
    vals = np.zeros((npb, 3, nS, 3), complex)
    IV = np.zeros((npb, nS), complex)
    Vt, cAt, cVt = V[pb], cA[pb], cV[pb]
    for ls, sel, pts, w, static in groups:
        pr = greens.pair(lt, ls)
        sd = spline_data(pr)
        if sd is None:
            continue
        q = src[sel]
        if static is None:
            S0, S1, st = _EMPTY_S0, _EMPTY_S1, False
        else:
            S0, S1, st = static[0], static[1], True
        group_vals(vals, IV, np.ascontiguousarray(sel), np.ascontiguousarray(pts), np.ascontiguousarray(w),
                   V[q], cA[q], cV[q], st, S0, S1, r, wo, Vt, cAt, cVt, sd[0], sd[1],
                   complex(pr.cA), complex(pr.cV), float(pr.dz), jwmu, inv_jwe)
    return vals, IV


if ENABLED:
    @nb.njit(parallel=True, cache=True)
    def aperture_near(pt, ps, la, ls, start, nq, tpts, tw, sstart, spts, sw, Va, Vs, x, c, out):
        """Aperture coupling, near pairs (aperture.py): for pair p (test
        triangle pt[p], source triangle ps[p]) out[p, i, j] = sum_k sum_l
        w_k w_l (r_k - a_i) . G(r_k - r'_l) . (r'_l - b_j), G = h_a Rot - h_s Q,
        with rule la[p] for t and ls[p] for s (rule q has nq[q] points per
        triangle, those of t from start[q] + t nq[q] on in tpts, tw) and
        the spline (x, c) of [h_a, h_s]."""
        for p in nb.prange(pt.size):
            t, s = pt[p], ps[p]
            k0, l0 = start[la[p]] + t * nq[la[p]], sstart[ls[p]] + s * nq[ls[p]]
            for k in range(k0, k0 + nq[la[p]]):
                rx, ry, wk = tpts[k, 0], tpts[k, 1], tw[k]
                # A = sum_l w G r',  B = sum_l w G  (B row-major 2x2)
                Ax = 0j
                Ay = 0j
                Bxx = 0j
                Bxy = 0j
                Byx = 0j
                Byy = 0j
                for l in range(l0, l0 + nq[ls[p]]):
                    dx = rx - spts[l, 0]
                    dy = ry - spts[l, 1]
                    r2 = dx * dx + dy * dy
                    rho = np.sqrt(r2)
                    ha, hs = _spline2(x, c, rho)
                    if r2 > 0:
                        c2 = (dx * dx - dy * dy) / r2
                        s2 = 2 * dx * dy / r2
                    else:
                        c2 = 0.0
                        s2 = 0.0
                    w = sw[l]
                    gxx = w * hs * s2
                    gxy = w * (ha - hs * c2)
                    gyx = w * (-ha - hs * c2)
                    gyy = -w * hs * s2
                    Bxx += gxx
                    Bxy += gxy
                    Byx += gyx
                    Byy += gyy
                    Ax += gxx * spts[l, 0] + gxy * spts[l, 1]
                    Ay += gyx * spts[l, 0] + gyy * spts[l, 1]
                for j in range(3):
                    bx, by = Vs[s, j, 0], Vs[s, j, 1]
                    vx = Ax - (Bxx * bx + Bxy * by)
                    vy = Ay - (Byx * bx + Byy * by)
                    for i in range(3):
                        out[p, i, j] += wk * ((rx - Va[t, i, 0]) * vx + (ry - Va[t, i, 1]) * vy)

    @nb.njit(parallel=True, cache=True)
    def aperture_end(nt, ns, la, ls, start, nq, tpts, tw, sstart, spts, sw, Va, x, c):
        """Aperture coupling of charge on ns triangles (aperture.ApertureModel._end_add): out[t, i, s] = sum_k sum_l w_k w_l
        (r_k - a_i) . phi_kl h(|r_k - r'_l|), h the spline (x, c), with the rules la, ls (nt ns) of the pairs, as in `aperture_near`."""
        out = np.zeros((nt, 3, ns), np.complex128)
        n = x.size - 1
        for t in nb.prange(nt):
            for s in range(ns):
                p = t * ns + s
                k0, l0 = start[la[p]] + t * nq[la[p]], sstart[ls[p]] + s * nq[ls[p]]
                for k in range(k0, k0 + nq[la[p]]):
                    rx, ry = tpts[k, 0], tpts[k, 1]
                    hx = hy = 0j
                    for l in range(l0, l0 + nq[ls[p]]):
                        dx, dy = rx - spts[l, 0], ry - spts[l, 1]
                        rho = np.sqrt(dx * dx + dy * dy)
                        if rho < 1e-12:
                            continue
                        i = min(max(np.searchsorted(x, rho, side="right") - 1, 0), n - 1)
                        u = rho - x[i]
                        h = sw[l] * (((c[0, i] * u + c[1, i]) * u + c[2, i]) * u + c[3, i]) / rho
                        hx -= h * dy
                        hy += h * dx
                    for i in range(3):
                        out[t, i, s] += tw[k] * ((rx - Va[t, i, 0]) * hx + (ry - Va[t, i, 1]) * hy)
        return out

    @nb.njit(parallel=True, cache=True)
    def aperture_far(t0, t1, nptr, nind, Pa, Wa, Va, cAa, Ps, Ws, Vs, cAs, bs, ncol, x, c):
        """Aperture coupling of the aperture triangles t0 ... t1 - 1 with all source triangles but the near ones nind[nptr[t]:nptr[t + 1]],
        rules of few points (Pa (nt, K, 2), Wa (nt, K); Ps, Ws): (t1 - t0, 3, ncol), the sources' half-bases summed into columns bs."""
        ns = Ps.shape[0]
        out = np.zeros((t1 - t0, 3, ncol), np.complex128)
        for t in nb.prange(t0, t1):
            skip = np.zeros(ns, np.bool_)
            skip[nind[nptr[t]:nptr[t + 1]]] = True
            for s in range(ns):
                if skip[s]:
                    continue
                for k in range(Pa.shape[1]):
                    rx, ry, wk = Pa[t, k, 0], Pa[t, k, 1], Wa[t, k]
                    Ax = Ay = Bxx = Bxy = Byx = Byy = 0j
                    for l in range(Ps.shape[1]):
                        px, py = Ps[s, l, 0], Ps[s, l, 1]
                        dx, dy = rx - px, ry - py
                        r2 = dx * dx + dy * dy
                        ha, hs = _spline2(x, c, np.sqrt(r2))
                        c2, s2 = ((dx * dx - dy * dy) / r2, 2 * dx * dy / r2) if r2 > 0 else (0.0, 0.0)
                        w = Ws[s, l]
                        gxx, gxy, gyx = w * hs * s2, w * (ha - hs * c2), w * (-ha - hs * c2)
                        Bxx += gxx
                        Bxy += gxy
                        Byx += gyx
                        Byy -= gxx
                        Ax += gxx * px + gxy * py
                        Ay += gyx * px - gxx * py
                    for j in range(3):
                        b = bs[s, j]
                        if b < 0:
                            continue
                        vx = cAs[s, j] * (Ax - (Bxx * Vs[s, j, 0] + Bxy * Vs[s, j, 1]))
                        vy = cAs[s, j] * (Ay - (Byx * Vs[s, j, 0] + Byy * Vs[s, j, 1]))
                        for i in range(3):
                            out[t - t0, i, b] += wk * cAa[t, i] * ((rx - Va[t, i, 0]) * vx + (ry - Va[t, i, 1]) * vy)
        return out


if ENABLED:
    @nb.njit(cache=True, inline="always")
    def _box2(C, h, X, Y):
        """[A, V] of the box correction table (box.BoxTable) at |X|, |Y|."""
        tx, ty = abs(X) / h, abs(Y) / h
        ix, iy = int(tx), int(ty)
        f, e = tx - ix, ty - iy
        g, d = 1 - f, 1 - e
        wx = (g * g * g / 6, 2 / 3 - f * f * (1 - 0.5 * f), 2 / 3 - g * g * (1 - 0.5 * g), f * f * f / 6)
        wy = (d * d * d / 6, 2 / 3 - e * e * (1 - 0.5 * e), 2 / 3 - d * d * (1 - 0.5 * d), e * e * e / 6)
        a = 0j
        v = 0j
        for p in range(4):
            i = abs(ix - 1 + p)
            for q in range(4):
                j = abs(iy - 1 + q)
                w = wx[p] * wy[q]
                a += w * C[i, j, 0]
                v += w * C[i, j, 1]
        return a, v

    @nb.njit(cache=True, inline="always")
    def _box1(C, h, X, Y, comp):
        """Component comp of the box correction table (box.BoxTable) at |X|, |Y|."""
        tx, ty = abs(X) / h, abs(Y) / h
        ix, iy = int(tx), int(ty)
        f, e = tx - ix, ty - iy
        g, d = 1 - f, 1 - e
        wx = (g * g * g / 6, 2 / 3 - f * f * (1 - 0.5 * f), 2 / 3 - g * g * (1 - 0.5 * g), f * f * f / 6)
        wy = (d * d * d / 6, 2 / 3 - e * e * (1 - 0.5 * e), 2 / 3 - d * d * (1 - 0.5 * d), e * e * e / 6)
        v = 0j
        for p in range(4):
            for q in range(4):
                v += wx[p] * wy[q] * C[abs(ix - 1 + p), abs(iy - 1 + q), comp]
        return v

    @nb.njit(parallel=True, cache=True)
    def box_component(C, h, X, Y, comp):
        """Component comp of the box correction table (box.BoxTable) at the points |X|, |Y| (1-D)."""
        out = np.empty(X.size, np.complex128)
        for n in nb.prange(X.size):
            tx, ty = abs(X[n]) / h, abs(Y[n]) / h
            ix, iy = int(tx), int(ty)
            f, e = tx - ix, ty - iy
            g, d = 1 - f, 1 - e
            wx = (g * g * g / 6, 2 / 3 - f * f * (1 - 0.5 * f), 2 / 3 - g * g * (1 - 0.5 * g), f * f * f / 6)
            wy = (d * d * d / 6, 2 / 3 - e * e * (1 - 0.5 * e), 2 / 3 - d * d * (1 - 0.5 * d), e * e * e / 6)
            v = 0j
            for p in range(4):
                for q in range(4):
                    v += wx[p] * wy[q] * C[abs(ix - 1 + p), abs(iy - 1 + q), comp]
            out[n] = v
        return out

    @nb.njit(parallel=True, cache=True)
    def box_pick(C, h, X, Y, comp):
        """box_component with a component of its own for every point: comp (n,)."""
        out = np.empty(X.size, np.complex128)
        for n in nb.prange(X.size):
            tx, ty = abs(X[n]) / h, abs(Y[n]) / h
            ix, iy = int(tx), int(ty)
            f, e = tx - ix, ty - iy
            g, d = 1 - f, 1 - e
            wx = (g * g * g / 6, 2 / 3 - f * f * (1 - 0.5 * f), 2 / 3 - g * g * (1 - 0.5 * g), f * f * f / 6)
            wy = (d * d * d / 6, 2 / 3 - e * e * (1 - 0.5 * e), 2 / 3 - d * d * (1 - 0.5 * d), e * e * e / 6)
            v = 0j
            for p in range(4):
                for q in range(4):
                    v += wx[p] * wy[q] * C[abs(ix - 1 + p), abs(iy - 1 + q), comp[n]]
            out[n] = v
        return out

    @nb.njit(cache=True)
    def _static(T, rx, ry, dz):
        """Int 1/R and Int (r' - r)/R over the CCW triangle T (3, 2) (integrals.potential_integrals)."""
        I0 = 0.0
        Ix = 0.0
        Iy = 0.0
        d2 = dz * dz
        for i in range(3):
            mx, my = T[(i + 1) % 3, 0], T[(i + 1) % 3, 1]
            px, py = T[(i + 2) % 3, 0], T[(i + 2) % 3, 1]
            lx, ly = px - mx, py - my
            ln = np.sqrt(lx * lx + ly * ly)
            lx /= ln
            ly /= ln
            ux, uy = ly, -lx
            lm = (mx - rx) * lx + (my - ry) * ly
            lp = (px - rx) * lx + (py - ry) * ly
            t = (mx - rx) * ux + (my - ry) * uy
            Rm = np.sqrt((mx - rx) ** 2 + (my - ry) ** 2 + d2)
            Rp = np.sqrt((px - rx) ** 2 + (py - ry) ** 2 + d2)
            R02 = t * t + d2
            if np.sqrt(R02) <= 1e-12 * ln:
                lg = 0.0
            else:
                fp = Rp + lp if lp >= 0 else R02 / (Rp - lp)
                fm = Rm + lm if lm >= 0 else R02 / (Rm - lm)
                lg = np.log(fp / fm)
            I0 += t * lg
            if dz != 0.0:
                I0 -= dz * (np.arctan2(t * lp, R02 + dz * Rp) - np.arctan2(t * lm, R02 + dz * Rm))
            q = 0.5 * (R02 * lg + lp * Rp - lm * Rm)
            Ix += ux * q
            Iy += uy * q
        return I0, Ix, Iy

    @nb.njit(parallel=True, cache=True)
    def line_volts(pts, V, cen, area, size, q, x, c, cW, dz, near, far, q7, w7, q3, w3):
        """Sum over the triangles of charge density q (Nt, E) x Int K_W (Solver.line_voltage) at pts (M, 2), as (M, E)."""
        M, Nt, E = pts.shape[0], V.shape[0], q.shape[1]
        out = np.zeros((M, E), np.complex128)
        for m in nb.prange(M):
            rx, ry = pts[m, 0], pts[m, 1]
            row = np.zeros(E, np.complex128)
            for t in range(Nt):
                dx, dy = rx - cen[t, 0], ry - cen[t, 1]
                rho = np.sqrt(dx * dx + dy * dy)
                rel = np.sqrt(rho * rho + dz * dz) / size[t]
                k = 0j
                if rel >= far:
                    k = _spline1(x, c, rho)
                    if cW != 0:
                        k += cW / (FOUR_PI * np.sqrt(rho * rho + dz * dz))
                else:
                    b, w = (q7, w7) if rel < near else (q3, w3)
                    for l in range(w.size):
                        ex = rx - b[l, 0] * V[t, 0, 0] - b[l, 1] * V[t, 1, 0] - b[l, 2] * V[t, 2, 0]
                        ey = ry - b[l, 0] * V[t, 0, 1] - b[l, 1] * V[t, 1, 1] - b[l, 2] * V[t, 2, 1]
                        R = np.sqrt(ex * ex + ey * ey)
                        s = _spline1(x, c, R)
                        if cW != 0 and rel >= near:
                            s += cW / (FOUR_PI * np.sqrt(R * R + dz * dz))
                        k += w[l] * s
                k *= area[t]
                if cW != 0 and rel < near:
                    k += cW * _static(V[t], rx, ry, abs(dz))[0] / FOUR_PI
                for e in range(E):
                    row[e] += k * q[t, e]
            out[m] = row
        return out

    @nb.njit(parallel=True, cache=True)
    def box_line_matrix(pts, V, cen, area, size, x, c, cW, dz, near, far, q7, w7, q3, w3, C, h, a, b):
        """Int K_W over every triangle at pts, (M, Nt), in a shielding box: the open kernel by the rules of line_volts, the three
        mirror images nearest to the point likewise, and the rest from the table C (box.BoxTable). Coordinates from the box corner."""
        M, Nt = pts.shape[0], V.shape[0]
        out = np.empty((M, Nt), np.complex128)
        for m in nb.prange(M):
            rx, ry = pts[m, 0], pts[m, 1]
            Vm = np.empty((3, 2))
            for t in range(Nt):
                tot = 0j
                for cl in range(4):
                    sx = 1.0 if cl in (0, 2) else -1.0
                    sy = 1.0 if cl in (0, 1) else -1.0
                    ox = 2 * a if (sx < 0 and rx + cen[t, 0] > a) else 0.0
                    oy = 2 * b if (sy < 0 and ry + cen[t, 1] > b) else 0.0
                    sg = sx * sy
                    for i in range(3):  # counter-clockwise, for the closed form
                        ii = i if sg > 0 else 2 - i
                        Vm[i, 0] = sx * V[t, ii, 0] + ox
                        Vm[i, 1] = sy * V[t, ii, 1] + oy
                    dx, dy = rx - (sx * cen[t, 0] + ox), ry - (sy * cen[t, 1] + oy)
                    rel = np.sqrt(dx * dx + dy * dy + dz * dz) / size[t]
                    L = 7 if rel < near else 3 if (rel < far or cl == 0) else 1
                    k = 0j
                    for l in range(L):
                        if L == 7:
                            b0, b1, b2, wl = q7[l, 0], q7[l, 1], q7[l, 2], w7[l]
                        elif L == 3:
                            b0, b1, b2, wl = q3[l, 0], q3[l, 1], q3[l, 2], w3[l]
                        else:
                            b0, b1, b2, wl = 1 / 3, 1 / 3, 1 / 3, 1.0
                        ex = rx - b0 * Vm[0, 0] - b1 * Vm[1, 0] - b2 * Vm[2, 0]
                        ey = ry - b0 * Vm[0, 1] - b1 * Vm[1, 1] - b2 * Vm[2, 1]
                        R = np.sqrt(ex * ex + ey * ey)
                        s = _spline1(x, c, R) + _box1(C, h, ex, ey, 2)
                        if cW != 0 and rel >= near:
                            s += cW / (FOUR_PI * np.sqrt(R * R + dz * dz))
                        k += wl * s
                    k *= area[t]
                    if cW != 0 and rel < near:
                        k += cW * _static(Vm, rx, ry, abs(dz))[0] / FOUR_PI
                    tot += sg * k
                out[m, t] = tot
        return out

    @nb.njit(parallel=True, cache=True)
    def box_vals(vals, IVout, pb, src, V, cA, cV, q7, w7, q3, w3, cen, area, size, x, c, kA, kV, dz, C, h, a, b,
                 jwmu, inv_jwe, near, far):
        """Box terms of test triangles pb against source triangles src (box.py). Coordinates from the box corner.
        Every image class places the mirrored source at its position nearest to the test triangle; D holds the rest."""
        npb = pb.size
        K = q7.shape[1]
        for is_ in nb.prange(src.size):
            s = src[is_]
            Vm = np.empty((3, 2))
            Vo = np.empty((3, 2))
            for p in range(npb):
                t = pb[p]
                for cl in range(4):
                    sx = 1.0 if cl in (0, 2) else -1.0
                    sy = 1.0 if cl in (0, 1) else -1.0
                    ox = 2 * a if (sx < 0 and cen[t, 0] + cen[s, 0] > a) else 0.0
                    oy = 2 * b if (sy < 0 and cen[t, 1] + cen[s, 1] > b) else 0.0
                    sg = sx * sy
                    for i in range(3):
                        Vm[i, 0] = sx * V[s, i, 0] + ox
                        Vm[i, 1] = sy * V[s, i, 1] + oy
                    dx = cen[t, 0] - (sx * cen[s, 0] + ox)
                    dy = cen[t, 1] - (sy * cen[s, 1] + oy)
                    rel = np.sqrt(dx * dx + dy * dy + dz * dz) / max(size[t], size[s])
                    direct = cl == 0
                    static = (not direct) and rel < near
                    if static:  # counter-clockwise copy for the closed forms
                        for i in range(3):
                            ii = i if sg > 0 else 2 - i
                            Vo[i, 0] = Vm[ii, 0]
                            Vo[i, 1] = Vm[ii, 1]
                    L = 3 if (direct or static or rel < far) else 1
                    if static:
                        L = 7
                    IA = np.zeros((3, 3), np.complex128)
                    IV = 0j
                    for k in range(K):
                        rx, ry, wk = q7[t, k, 0], q7[t, k, 1], w7[t, k]
                        k0a = 0j
                        k1x = 0j
                        k1y = 0j
                        k0v = 0j
                        if static:
                            I0, Ix, Iy = _static(Vo, rx, ry, dz)
                            I0 /= FOUR_PI
                            k0a = kA * I0
                            k1x = kA * (rx * I0 + Ix / FOUR_PI)
                            k1y = kA * (ry * I0 + Iy / FOUR_PI)
                            k0v = kV * I0
                        for l in range(L):
                            if L == 7:
                                px, py, wl = q7[s, l, 0], q7[s, l, 1], w7[s, l]
                            elif L == 3:
                                px, py, wl = q3[s, l, 0], q3[s, l, 1], w3[s, l]
                            else:
                                px, py, wl = cen[s, 0], cen[s, 1], area[s]
                            px = sx * px + ox
                            py = sy * py + oy
                            ddx, ddy = rx - px, ry - py
                            sa, sv = _box2(C, h, ddx, ddy)
                            if not direct:
                                R = np.sqrt(ddx * ddx + ddy * ddy)
                                ga, gv = _spline2(x, c, R)
                                sa += ga
                                sv += gv
                                if not static:
                                    inv = 1 / (FOUR_PI * np.sqrt(R * R + dz * dz))
                                    sa += kA * inv
                                    sv += kV * inv
                            saw = sa * wl
                            k0a += saw
                            k1x += saw * px
                            k1y += saw * py
                            k0v += sv * wl
                        IV += wk * k0v
                        for i in range(3):
                            ax = wk * (rx - V[t, i, 0])
                            ay = wk * (ry - V[t, i, 1])
                            t1 = ax * k1x + ay * k1y
                            for j in range(3):
                                # mirrored rooftop: s (r' - b) with r', b both mirrored
                                IA[i, j] += t1 - (ax * Vm[j, 0] + ay * Vm[j, 1]) * k0a
                    IVout[p, s] += sg * IV
                    for i in range(3):
                        for j in range(3):
                            vals[p, i, s, j] += sg * (jwmu * cA[t, i] * cA[s, j] * IA[i, j]
                                                      + inv_jwe * cV[t, i] * cV[s, j] * IV)


if ENABLED:
    @nb.njit(parallel=True, cache=True)
    def _csr_block(indptr, indices, data, X, Y):
        k = X.shape[1]
        for i in nb.prange(indptr.size - 1):
            acc = np.zeros(k, np.complex128)
            for p in range(indptr[i], indptr[i + 1]):
                v, j = data[p], indices[p]
                for c in range(k):
                    acc[c] += v * X[j, c]
            Y[i] = acc


def csr_dot(A, x):
    """A @ x for a complex csr matrix; several columns at once run in parallel over the rows (8 columns cost little more than
    one with scipy, which works on one thread)."""
    if not ENABLED or x.ndim == 1 or x.shape[1] == 1 or A.format != "csr":
        return A @ x
    Y = np.empty((A.shape[0], x.shape[1]), complex)
    _csr_block(A.indptr, A.indices, A.data.astype(complex, copy=False), np.ascontiguousarray(x, dtype=complex), Y)
    return Y


if ENABLED:
    @nb.njit(parallel=True, cache=True, error_model="numpy")
    def poisson(P, s, A, B):
        """sheetloss.poisson, compiled."""
        out = np.empty(P.shape[0])
        for i in nb.prange(P.shape[0]):
            h, tot = s[i], 0.0
            for e in range(A.shape[0]):
                ax, ay, bx, by = A[e, 0] - P[i, 0], A[e, 1] - P[i, 1], B[e, 0] - P[i, 0], B[e, 1] - P[i, 1]
                tx, ty = bx - ax, by - ay
                L = np.sqrt(tx * tx + ty * ty)
                tx, ty = tx / L, ty / L
                p = ax * ty - ay * tx
                q = abs(p)
                if q == 0.0:
                    continue
                u, v = bx * tx + by * ty, ax * tx + ay * ty
                f = np.arctan2(u, q) - np.arctan2(h * u, q * np.sqrt(q * q + u * u + h * h)) \
                    - np.arctan2(v, q) + np.arctan2(h * v, q * np.sqrt(q * q + v * v + h * h))
                tot += f if p > 0 else -f
            out[i] = tot / (2 * np.pi)
        return out


if ENABLED:  # sums of stored symmetric matrices (apinterp.py); rows k and n - 1 - k together: equal shares for the threads
    @nb.njit(parallel=True, cache=True)
    def pack(M):
        """The upper triangle of M, row by row, in single precision."""
        n = M.shape[0]
        out = np.empty(n * (n + 1) // 2, np.complex64)
        for k in nb.prange((n + 1) // 2):
            for i in range(k, n - k, max(n - 1 - 2 * k, 1)):
                a = i * n - i * (i + 1) // 2
                for j in range(i, n):
                    out[a + j] = M[i, j]
        return out

    @nb.njit(parallel=True, cache=True)
    def add_packed(M, P, w):
        """Upper triangle of M += w P, P from pack()."""
        n = M.shape[0]
        for k in nb.prange((n + 1) // 2):
            for i in range(k, n - k, max(n - 1 - 2 * k, 1)):
                a = i * n - i * (i + 1) // 2
                for j in range(i, n):
                    M[i, j] += w * P[a + j]

    @nb.njit(parallel=True, cache=True)
    def add_scaled(y, x, w):
        for i in nb.prange(y.size):
            y[i] += w * x[i]

    @nb.njit(parallel=True, cache=True)
    def add_charges(M, K, t, d, f):
        """Upper triangle of M += f div^T K div: basis m has the charge d[m, a] on the triangles t[m, a], a = 0, 1."""
        n = M.shape[0]
        for k in nb.prange((n + 1) // 2):
            for i in range(k, n - k, max(n - 1 - 2 * k, 1)):
                p, q, a, b = t[i, 0], t[i, 1], f * d[i, 0], f * d[i, 1]
                for j in range(i, n):
                    u, v = t[j, 0], t[j, 1]
                    M[i, j] += (a * K[p, u] + b * K[q, u]) * d[j, 0] + (a * K[p, v] + b * K[q, v]) * d[j, 1]

    @nb.njit(parallel=True, cache=True)
    def mirror(M, f=1.0):
        """M = f x its upper triangle, made symmetric."""
        n, B = M.shape[0], 64
        for i in nb.prange(n):
            for j in range(i, n):
                M[i, j] *= f
        m = (n + B - 1) // B
        for bi in nb.prange(m):
            for bj in range(bi + 1):  # lower blocks
                for i in range(bi * B, min(n, bi * B + B)):
                    for j in range(bj * B, min(i, bj * B + B)):
                        M[i, j] = M[j, i]

    @nb.njit(parallel=True, cache=True)
    def add_real(M, Q, w):
        """M += w Q[:n, :n], Q real."""
        for i in nb.prange(M.shape[0]):
            for j in range(M.shape[1]):
                M[i, j] += w * Q[i, j]
