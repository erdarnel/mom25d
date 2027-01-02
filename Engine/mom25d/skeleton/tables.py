"""Fast tables of the Green's functions of a layered stack, between all pairs of metal levels.

The kernels are those of `mom25d.layered` (vector potential A, scalar potential V, mixed-potential form),
tabulated as g = smooth(rho) + c / (4 pi R), R = sqrt(rho^2 + dz^2). What is different is how the smooth
part is computed.

Interfaces that exist only because a metal level lies there are dropped first, which leaves the layers of
different materials. For two levels in the same layer (thickness d, permittivity eps) the spectrum is then
known in closed form. With u = sqrt(k^2 - eps k0^2), heights z above the bottom of the layer, p = exp(-u z),
q = exp(-u (d - z)), E = exp(-u d) and the reflection coefficients Gd, Gu of everything below and above the
layer (TE and TM separately):

    B_ij = [Gd p_i p_j + Gu q_i q_j + Gd Gu E (q_i p_j + p_i q_j)] / (1 - Gd Gu E^2)
    A:  exp(-u |zi - zj|) / (2 u)       +  B_TE / (2 u)
    V:  exp(-u |zi - zj|) / (2 u eps)   +  [k^2 B_TM / eps - k0^2 (B_TM - B_TE)] / (2 u k^2)

The first term is the direct wave exp(-jkR) / (4 pi R) and is evaluated in closed form. The remainder decays
like exp(-k D), D being the smallest distance to a mirror image (twice the distance to the nearest
interface). The integral therefore ends at k = ln(1 / accuracy) / D instead of 20 / (thinnest sublayer), and
a fine subdivision of the stack by many metal levels costs nothing.

General case (metal in several layers, or on or close to an interface of two materials): the voltage is
passed on from layer to layer with the transmission coefficients, the static mirror images at the interfaces
are evaluated in closed form as well, and the spectrum itself shows how far the integral has to reach. For a
level exactly on an interface the source and its image coincide; they get one common mean wavenumber,
because otherwise the remainder would only decay like (k0 / k)^2 there.

The integration path does not depend on frequency: it rises at 45 degrees from the origin to a (1 + j) with
a = LIFT / rho_max, passes all poles and branch points at this height and then returns to the real axis.
J0(k rho) is computed once per stack at a few distances rho (Chebyshev pieces, each twice as long as the one
before). Per frequency only the reflection coefficients, one matrix product and the interpolation to the
table remain.

Error control: the reflected part is also computed at four distances for the outermost levels on a second
path with another height and more nodes, and the interpolation error of the table is estimated from the jump
of the third derivative. The larger one is `GreenTable.error`, relative to the whole kernel at the same
distance (or to 1 % of the free-space kernel, if that is larger). The check runs for every frequency outside
the range already checked. If the error is too large the path is refined, and if that does not help the
table is sampled from `mom25d.layered.LayeredGreens`.
"""

import threading
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import chebyshev
from scipy.interpolate import CubicSpline
from scipy.special import j0, jv

from ..constants import C0, MU0
from ..layered import make_greens
from .threads import one_blas_thread

FOUR_PI = 4 * np.pi
LIFT = 1.5  # height of the integration path times rho_max
PATH_FREQ = 300e9  # a path is built for at least this frequency [Hz], so that one path serves a whole sweep
NODES = 28.0  # table steps per sqrt(rho_max / D) at accuracy 1e-7 (interpolation error about 2e-8)
MIN_NODES, MAX_NODES = 150, 4000
CHEBYSHEV_NODES = 12  # distances per Chebyshev piece
REFINEMENTS = 3  # attempts, each with a finer path and table, before falling back to LayeredGreens
FIT_CONDITION = 1e7  # condition number of the fit in `GreenTable.split` above which the farthest image is dropped
MIN_IMAGES = 3  # `GreenTable.split` keeps at least this many images
COINCIDENT = 1e-13  # heights closer than this are the same [m]
WEAK_IMAGE = 1e-3  # images weaker than this part of the direct wave are not reported in `GreenTable.nearest_image`


@dataclass
class GreenTable:
    """Green's functions between all pairs of L metal levels at one frequency.

    With x = sqrt(rho) * step, k = int(x), d = x - k and c = smooth[i, j, k]:

        gA = ((c[6] d + c[4]) d + c[2]) d + c[0] + cA[i, j] / (4 pi R),      R = sqrt(rho^2 + dz[i, j]^2)
        gV = ((c[7] d + c[5]) d + c[3]) d + c[1] + cV[i, j] / (4 pi R)

    omega         : angular frequency [rad/s]
    smooth        : complex (L, L, n, 8), cubic polynomials per step
    step          : steps per sqrt(m)
    cA, cV        : complex (L, L), factors of the closed 1 / (4 pi R) part
    dz            : (L, L), height differences [m]
    tube_sections : sections of the stack for via currents, as Stackup.via_sections()
    error         : estimated relative error (nan for a table sampled from LayeredGreens)

    nearest_image : (L, L), distance [m] of the nearest static mirror image of the source in the interfaces of the
                    stack, or None. `smooth` contains the images; if the distance is small they are as sharp as the
                    direct wave
    """

    omega: float
    smooth: np.ndarray
    step: float
    cA: np.ndarray
    cV: np.ndarray
    dz: np.ndarray
    tube_sections: list
    error: float
    nearest_image: np.ndarray = None

    def split(self, i, j, distance, reach):
        """Write the smooth part of a level pair as images plus a rest that is smooth on the scale of `reach`.

        distance (m,): the images are factor / (4 pi sqrt(rho^2 + distance^2)); [m]
        Returns the factors (m, 2) for A and V and the rest in the format of `smooth[i, j]`.

        The factors are fitted up to reach / 2 together with a polynomial in rho^2. Several images at growing
        distances also stand for what a thin layer adds with its many reflections. Closer than reach / 4 the rest is
        that polynomial, so what the fit misses is dropped there: a small peak at rho = 0 has next to no integral, but
        a quadrature with points on top of each other would take it for a wide one. Between the plates of a capacitor
        that error grows with (cell size / distance of the plates)^2. For the same reason the fit makes the integral
        of what is dropped zero, and its second moment.

        If the condition number of the fit is above `FIT_CONDITION` the farthest image is left out (its factor is 0),
        down to `MIN_IMAGES`: with four images on a film of a few 10 nm and cells of 1 um it is 1.3e7, and 1e-11 of
        relative noise in the table (another library version) then moved the factors so far that C was 2.5 times too
        large, while the estimated error of the solver did not show it."""
        smooth = self.smooth[i, j]
        n = len(smooth)
        root = np.arange(n + 1) / self.step
        rho2 = root**4
        k = min(n, max(20, int(np.ceil(np.sqrt(reach / 2) * self.step))))
        t = rho2 / rho2[k]
        value = np.c_[1 / np.sqrt(rho2[:, None] + distance**2) / FOUR_PI, np.ones(n + 1), t, t * t]
        # derivatives per table step
        slope = np.c_[-2 * root[:, None] ** 3 / self.step * value[:, :-3] ** 3 * FOUR_PI**2, np.zeros(n + 1),
                      4 * root**3 / self.step / rho2[k], 8 * t * root**3 / self.step / rho2[k]]
        end = smooth[-1].reshape(4, 2)
        table = np.r_[smooth[:, :2], [end.sum(0)]], np.r_[smooth[:, 2:4], [np.arange(4) @ end]]
        u = np.clip((root / np.sqrt(reach / 4) - 1) / (np.sqrt(2) - 1), 0, 1)
        window = 1 - u * u * (3 - 2 * u)  # 1 up to reach / 4, 0 from reach / 2 on
        fall = -6 * u * (1 - u) / (np.sqrt(reach / 4) * (np.sqrt(2) - 1) * self.step)

        ring = window[:k] * root[:k] ** 3  # rho d(rho) per table step
        moments = 1e3 * np.sqrt(k) / ring.sum() * np.stack([ring, ring * t[:k]])
        size = abs(value[:k]).max(0)
        rhs = np.r_[table[0][:k], moments @ table[0][:k]]
        columns = np.arange(len(size))
        while True:  # drop the farthest image while the fit is ill-conditioned
            matrix = np.r_[value[:k][:, columns], moments @ value[:k][:, columns]] / size[columns]
            singular = np.linalg.svd(matrix, compute_uv=False)
            if singular[0] > FIT_CONDITION * singular[-1] and len(columns) > 3 + MIN_IMAGES:
                columns = np.delete(columns, len(columns) - 4)
                continue
            break
        factors = np.zeros((len(size), 2), complex)
        factors[columns] = np.linalg.lstsq(matrix, rhs, rcond=1e-9)[0] / size[columns, None]
        missed = [part - basis @ factors for part, basis in zip(table, (value, slope))]
        m = len(distance)
        value = value[:, :m] @ factors[:m] + window[:, None] * missed[0]
        slope = slope[:, :m] @ factors[:m] + window[:, None] * missed[1] + fall[:, None] * missed[0]
        step = np.diff(value, axis=0)
        cubic = value[:-1], slope[:-1], 3 * step - 2 * slope[:-1] - slope[1:], slope[:-1] + slope[1:] - 2 * step
        return factors[:m], smooth - np.stack(cubic, 1).reshape(n, 8)

    @classmethod
    def from_layered(cls, greens, rho_max=None, n=1500):
        """Table with n steps up to rho_max (default: greens.rho_max), sampled from a LayeredGreens object or
        from a SectionedGreens object, which does not know its rho_max."""
        levels = range(len(greens.levels))
        shape = (len(levels), len(levels))
        root = np.linspace(0, np.sqrt(greens.rho_max if rho_max is None else rho_max), n + 1)
        smooth = np.empty((*shape, n, 8), complex)
        cA, cV = np.empty(shape, complex), np.empty(shape, complex)
        dz = np.empty(shape)
        powers = root[1] ** np.arange(4)
        for i in levels:
            for j in levels:
                pair = greens.pair(i, j)
                spline = CubicSpline(root, np.stack(pair.smooth(root * root), -1))
                coefficients = spline.c[::-1] * powers[:, None, None]  # (power, step, A or V)
                smooth[i, j] = coefficients.transpose(1, 0, 2).reshape(n, 8)
                cA[i, j], cV[i, j], dz[i, j] = pair.cA, pair.cV, pair.dz
        return cls(greens.omega, smooth, 1 / root[1], cA, cV, dz, greens.via_sections(), float("nan"))


# ---------------------------------------------------------------- once per stack: integration path
def _gauss_panels(corners, order):
    """Gauss nodes and weights on the panels between the (real or complex) corners."""
    x, w = np.polynomial.legendre.leggauss(order)
    corners = np.asarray(corners)
    half = np.diff(corners)[:, None] / 2
    return (corners[:-1, None] + half * (1 + x)).ravel(), (half * w).ravel()


def _integration_path(rho_max, decay, k_poles, lift, accuracy, density):
    """Nodes and weights of the Sommerfeld path: (k, w) of its complex part, then (k, w) of its real part.

    decay   : the integrand falls like exp(-k decay)
    k_poles : all poles and branch points lie below this wavenumber
    density : factor on the number of Gauss nodes per panel"""
    height = lift / rho_max
    top = max(k_poles, height) + height
    order = int(np.ceil(14 * density))
    rise = (1 + 1j) * height * np.r_[0, 4.0 ** np.arange(-9, 1)]
    n_flat = max(2, int(np.ceil((top - height) / (2 * height))))
    flat = np.linspace(height, top, n_flat + 1) + 1j * height
    parts = [_gauss_panels(rise, order),
             _gauss_panels(flat, order),
             _gauss_panels([top + 1j * height, top + 2 * height], order)]
    k_end = max(np.log(1 / accuracy) / decay, top + 4 * height)
    corners = [top + 2 * height]
    while corners[-1] < k_end:
        # short panels right behind the poles, later 44 radians of J0(k rho_max) per panel
        corners.append(corners[-1] + min(44 / rho_max, corners[-1] - top + height))
    k_complex, w_complex = (np.concatenate(q) for q in zip(*parts))
    k_real, w_real = _gauss_panels(corners, int(np.ceil(24 * density)))
    return k_complex, w_complex, k_real, w_real


def _bessel_j0(rho, k):
    """J0(rho k) for complex k, shape (rho, k): power series for small arguments (much faster than jv)."""
    out = np.empty((len(rho), len(k)), complex)
    small = abs(k) * rho.max() < 3
    if small.any():
        q = -(np.outer(rho, k[small]) / 2) ** 2
        series = np.ones_like(q)
        for m in range(17, 0, -1):
            series = 1 + q * series / (m * m)
        out[:, small] = series
    out[:, ~small] = jv(0, np.outer(rho, k[~small]))
    return out


def _inverse_transform(rho, k_complex, w_complex, k_real, w_real):
    """Matrices (rho, k) of (1 / 2 pi) Int J0(k rho) k f(k) dk, for the two parts of the path."""
    to_rho_complex = _bessel_j0(rho, k_complex) * (w_complex * k_complex / (2 * np.pi))
    to_rho_real = j0(np.outer(rho, k_real)) * (w_real * k_real / (2 * np.pi))
    return to_rho_complex, to_rho_real


class _Path:
    """Nodes in k and rho, and the fixed matrices spectrum -> Chebyshev distances -> table nodes.

    k, n_complex  : path nodes, the first n_complex are complex
    root, rho     : table nodes, uniform in root = sqrt(rho)
    to_rho_*      : spectrum -> values at the Chebyshev distances (complex and real part of the path)
    pieces        : per Chebyshev piece the first table node, the end, and the matrices to values and to
                    derivatives by node number
    check_*       : second path, table nodes at which it is evaluated, and its matrix
    checked       : (lowest frequency, highest frequency, largest error) of the checks passed so far, or None
    """

    def __init__(self, rho_max, decay, k_poles, n, accuracy, density):
        self.k_poles = k_poles
        self.n = n
        self.checked = None
        path = _integration_path(rho_max, decay, k_poles, LIFT, accuracy, density)
        self.n_complex = len(path[0])
        self.k = np.r_[path[0], path[2]]
        self.root = np.linspace(0, np.sqrt(rho_max), n + 1)
        self.rho = self.root * self.root
        distances = self._build_pieces(rho_max, decay, k_poles)
        self.to_rho_complex, self.to_rho_real = _inverse_transform(distances, *path)
        # the check uses another height of the path, denser nodes and a longer range
        path = _integration_path(rho_max, decay, k_poles, 0.9 * LIFT, accuracy * 1e-2, 1.25 * density)
        self.check_k = np.r_[path[0], path[2]]
        at = np.searchsorted(self.rho, [0.02 * decay, 0.8 * decay, np.sqrt(decay * rho_max), 0.97 * rho_max])
        self.check_nodes = np.unique(at.clip(0, n))
        self.check_to_rho = np.hstack(_inverse_transform(self.rho[self.check_nodes], *path))

    def _build_pieces(self, rho_max, decay, k_poles):
        """Fill `pieces` and return the Chebyshev distances of all of them.

        The first piece ends at `decay` and is a series in rho^2 (the remainder is even in rho). The next
        ones grow geometrically, none is longer than 6 radians of the fastest wave."""
        doublings = max(1, int(np.ceil(np.log2(rho_max / decay)))) if rho_max > decay else 0
        if doublings:
            ends = decay * (rho_max / decay) ** (np.arange(doublings + 1) / doublings)
        else:
            ends = np.array([rho_max])
        intervals = [(0.0, ends[0])]
        for a, b in zip(ends, ends[1:]):
            cuts = np.linspace(a, b, max(1, int(np.ceil((b - a) * k_poles / 6))) + 1)
            intervals += list(zip(cuts[:-1], cuts[1:]))
        n_cheb = CHEBYSHEV_NODES
        t = np.cos(np.pi * (np.arange(n_cheb) + 0.5) / n_cheb)
        to_series = np.linalg.inv(chebyshev.chebvander(t, n_cheb - 1))
        derivative = chebyshev.chebder(np.eye(n_cheb))
        stops = np.searchsorted(self.rho, [b for _, b in intervals], side="right")
        stops[-1] = self.n + 1
        self.pieces = []
        distances = []
        start = 0
        for number, ((a, b), stop) in enumerate(zip(intervals, stops)):
            rho = self.rho[start:stop]
            if number == 0:
                x, dx = 2 * (rho / b) ** 2 - 1, 4 * rho / b**2
                distances.append(b * np.sqrt((1 + t) / 2))
            else:
                x, dx = (2 * rho - a - b) / (b - a), 2 / (b - a)
                distances.append((a + b) / 2 + (b - a) / 2 * t)
            slope = dx * 2 * self.root[start:stop] * self.root[1]  # dx / d(node number)
            values = chebyshev.chebvander(x, n_cheb - 1) @ to_series
            slopes = ((chebyshev.chebvander(x, n_cheb - 2) @ derivative) * slope[:, None]) @ to_series
            self.pieces.append((start, stop, values.T, slopes.T))
            start = stop
        return np.concatenate(distances)


# ---------------------------------------------------------------- the stack at one frequency
def _open_bottom(stack):
    """True if there is a half space of air below the stack instead of a ground plane."""
    return getattr(stack, "bottom", "gnd") == "air"


def _ground_impedance(stack, freq):
    """Surface impedance of the ground plane [ohm]; 0 if it is lossless or if there is none."""
    return stack.surface_impedance(freq) if stack.ground_loss and not _open_bottom(stack) else 0.0


class _Layers:
    """Layers of different materials, and the metal levels sorted by height, at one frequency.

    thickness, eps   : per layer, eps complex
    level_z, order   : sorted heights of the levels, and their numbers in the order of the caller
    layer, height    : per level the layer that holds it and the height above the bottom of that layer
    general          : metal in several layers or close to an interface; static images are then taken out too
    decay            : the remainder of the spectrum falls like exp(-k decay); set by TableMaker if general
    nearest_image    : smallest distance to a mirror image that is evaluated in closed form
    margin           : per level the distance to the nearest interface
    lower, upper     : per pair of levels (P pairs, lower <= upper) the numbers of the two levels
    dz               : per pair the height difference
    k_direct (2, P)       : wavenumber of the direct wave, for A and V
    c_direct (2, P)       : its factor
    k_image (P,)          : wavenumber of the static images
    image_distance (2, P) : distance of the images at rho = 0, first below, then above
    c_image (2, 2, P)     : their factors (below or above, A or V, pair)
    on_interface          : pairs without height difference, exactly on an interface of two materials
    """

    def __init__(self, stack, levels, freq, rho_max):
        eps = np.array([d.eps_r * (1 - 1j * d.tand) for d in stack.layers])
        changes = np.nonzero(abs(np.diff(eps)) > 1e-12 * abs(eps[1:]))[0] + 1
        bounds = np.r_[0, changes, len(eps)]
        z = np.asarray(stack.z)[bounds]
        level_z = np.array([stack.level_z(name) for name in levels])
        self.order = np.argsort(level_z, kind="stable")
        self.level_z = level_z[self.order]
        self.freq = freq
        self.k0 = 2 * np.pi * freq / C0
        self.thickness = np.diff(z)
        self.eps = eps[bounds[:-1]]
        self.open_bottom = _open_bottom(stack)
        self.pec_top = stack.top == "pec"
        self.thinnest = min(d.t for d in stack.layers)
        above = np.searchsorted(z, self.level_z + 1e-12, side="right")
        self.layer = np.clip(above - 1, 0, len(self.thickness) - 1)
        self.height = self.level_z - z[self.layer]
        self.ground_impedance = _ground_impedance(stack, freq) / (1j * 2 * np.pi * freq * MU0)
        self.margin = np.minimum(self.height, self.thickness[self.layer] - self.height)
        self.decay = 2 * self.margin.min()
        self.general = self.layer[0] != self.layer[-1] or self.decay < 2e-3 * rho_max
        self._build_pairs()
        self.nearest_image = np.inf
        if self.general:
            used = (abs(self.c_image).max(1) > 0) & (self.image_distance - self.dz > COINCIDENT)
            self.nearest_image = self.image_distance[used].min(initial=np.inf)

    def key(self):
        """What the integration path depends on: the geometry and the real permittivities."""
        return (*np.round(self.thickness * 1e13), *np.round(self.eps.real, 9),
                *np.round(self.level_z * 1e13), self.open_bottom, self.pec_top)

    def _static_reflections(self):
        """Reflections for k -> infinity at the bottom and the top of every layer, each (TE or TM, layer)."""
        eps, last = self.eps, len(self.eps) - 1
        down, up = np.zeros((2, 2, len(eps)), complex)
        down[1, 1:] = (eps[1:] - eps[:-1]) / (eps[1:] + eps[:-1])
        up[1, :-1] = (eps[:-1] - eps[1:]) / (eps[:-1] + eps[1:])
        if self.open_bottom:
            down[1, 0] = (eps[0] - 1) / (eps[0] + 1)
        else:
            down[:, 0] = -1
        if self.pec_top:
            up[:, last] = -1
        else:
            up[1, last] = (eps[last] - 1) / (eps[last] + 1)
        return down, up

    def _build_pairs(self):
        """Direct wave and static images of every pair of levels (see the class docstring)."""
        eps, z = self.eps, self.height
        self.lower, self.upper = i, j = np.triu_indices(len(z))
        self.dz = self.level_z[j] - self.level_z[i]
        m, n = self.layer[i], self.layer[j]
        same = m == n
        self.reflect_down, self.reflect_up = self._static_reflections()
        # between two layers: static transmission (1 + reflection) of the interfaces, mean permittivity
        transmitted = np.cumprod(np.r_[1, 1 + self.reflect_up[1]])
        eps_height = np.cumsum(np.r_[0, self.thickness * eps])
        eps_path = eps_height[n] + z[j] * eps[n] - eps_height[m] - z[i] * eps[m]
        mean_eps = np.where(same, eps[m], eps_path / np.where(same, 1, self.dz))
        self.k_image = self.k0 * np.sqrt(mean_eps)
        self.k_direct = np.stack([self.k_image, self.k_image])
        self.c_direct = np.stack([np.ones(len(i), complex), transmitted[n] / transmitted[m] / eps[m]])
        to_top_i, to_top_j = self.thickness[m] - z[i], self.thickness[n] - z[j]
        self.image_distance = np.stack([np.where(same, z[i] + z[j], self.dz + 2 * z[i]),
                                        np.where(same, to_top_i + to_top_j, self.dz + 2 * to_top_j)])
        if self.general:
            self.c_image = np.stack([self.reflect_down[:, m], self.reflect_up[:, n]]) * self.c_direct
        else:
            self.c_image = np.zeros((2, 2, len(i)), complex)
        touches = np.minimum(z[i], to_top_i) < COINCIDENT
        self.on_interface = np.nonzero((self.dz < COINCIDENT) & touches)[0]
        with_air = np.r_[1.0, eps, 1.0]  # with_air[q + 1] is layer q
        for p in self.on_interface:
            # source and image coincide: one source, its mean wavenumber also matches the next term in 1/k^2
            at_top = int(z[i[p]] > COINCIDENT)
            b, a = eps[m[p]], with_air[m[p] + 2 * at_top]
            self.k_direct[:, p] = self.k0 * np.sqrt((a + b) / 2), self.k0 * np.sqrt(2 * a * b / (a + b))
            self.c_direct[1, p] = 2 / (a + b)
            self.c_image[at_top, :, p] = 0

    def subset(self, which):
        """The same stack with only the levels `which` (numbers in the sorted order)."""
        out = object.__new__(_Layers)
        out.__dict__.update(self.__dict__)
        out.level_z, out.height, out.layer = self.level_z[which], self.height[which], self.layer[which]
        out._build_pairs()
        return out

    def _reflections(self, k):
        """Per layer u and exp(-u d); per layer with metal (or between such layers) the (TE, TM) reflection
        coefficients at its bottom, looking down, and at its top, looking up."""
        k2, k02, eps, last = k * k, self.k0**2, self.eps, len(self.eps) - 1
        u = [np.sqrt(k2 - e * k02) for e in eps]  # principal value: the path stays in the first quadrant
        damping = [np.exp(-ui * d) for ui, d in zip(u, self.thickness)]
        u_air = np.sqrt(k2 - k02)

        def interface(eps_b, u_b, eps_a, u_a):
            """Wave in b meets a: (yb - ya) / (yb + ya), y = u (TE, without cancellation) or eps / u (TM)."""
            te = k02 * (eps_a - eps_b) / (u_a + u_b) ** 2
            tm = (eps_b * u_a - eps_a * u_b) / (eps_b * u_a + eps_a * u_b)
            return te, tm

        def through(a, b, beyond):
            """Interface of b to layer a, seen from b, with the reflections `beyond` on the far side of a."""
            round_trip = damping[a] * damping[a]
            near = interface(eps[b], u[b], eps[a], u[a])
            return tuple((r + g * round_trip) / (1 + r * g * round_trip) for r, g in zip(near, beyond))

        down = {0: interface(eps[0], u[0], 1.0, u_air) if self.open_bottom else (-1.0, -1.0)}
        up = {last: (-1.0, -1.0) if self.pec_top else interface(eps[last], u[last], 1.0, u_air)}
        for b in range(1, self.layer[-1] + 1):
            down[b] = through(b - 1, b, down[b - 1])
        for b in range(last - 1, self.layer[0] - 1, -1):
            up[b] = through(b + 1, b, up[b + 1])
        return u, damping, down, up

    def remainder(self, k):
        """(2, P, k) spectra of A and V without direct wave (general case: also without static images)."""
        u, damping, down, up = self._reflections(k)
        n_levels = len(self.height)
        out = np.empty((2, len(self.lower), k.size), complex)
        # pairs (i, i), (i, i + 1), ... start at first_pair[i]
        first_pair = np.r_[0, np.cumsum(np.arange(n_levels, 0, -1))]
        for m in np.unique(self.layer):
            levels = np.nonzero(self.layer == m)[0]
            z = self.height[levels][:, None]
            from_bottom, from_top = np.exp(-u[m] * z), np.exp(-u[m] * (self.thickness[m] - z))
            self._same_layer(out, first_pair, m, levels, k, u[m], damping[m], down[m], up[m],
                             from_bottom, from_top)
            if levels[-1] + 1 < n_levels:
                self._layers_above(out, first_pair, m, levels, k, u, damping, down[m], up,
                                   from_bottom, from_top)
        if self.general:
            self._subtract_static(out, k, u)
        return out

    def _same_layer(self, out, first_pair, m, levels, k, u, damping, down, up,
                    from_bottom, from_top):
        """Pairs inside layer m: B_ij of the module docstring, written into `out`."""
        eps, slow = self.eps[m], (self.k0 / k) ** 2
        half = 0.5 / u
        factors = []  # (TE, TM) x (image below, image above, both)
        for g_down, g_up in zip(down, up):
            x = half / (1 - g_down * g_up * damping * damping)
            factors.append((g_down * x, g_up * x, g_down * g_up * damping * x))
        for_a = list(factors[0])
        for_v = [tm / eps - slow * (tm - te) for te, tm in zip(*factors)]
        if self.general:
            for_a[0] = for_a[0] - self.reflect_down[0, m] * half
            for_a[1] = for_a[1] - self.reflect_up[0, m] * half
            for_v[0] = for_v[0] - self.reflect_down[1, m] / eps * half
            for_v[1] = for_v[1] - self.reflect_up[1, m] / eps * half
        for potential, (below, above, both) in enumerate((for_a, for_v)):
            on_bottom = below * from_bottom + both * from_top
            on_top = above * from_top + both * from_bottom
            for o, i in enumerate(levels):
                rows = out[potential, first_pair[i]:first_pair[i] + len(levels) - o]
                np.multiply(on_bottom[o:], from_bottom[o], out=rows)
                rows += on_top[o:] * from_top[o]

    def _layers_above(self, out, first_pair, m, levels, k, u, damping, down, up,
                      from_bottom, from_top):
        """Pairs with the lower level in layer m and the upper one in a higher layer, written into `out`."""
        first = levels[-1] + 1
        # (TE, TM) voltage at the top of layer m from a source at each of its levels
        at_top = []
        for g_down, g_up in zip(down, up[m]):
            incident = from_top + g_down * damping[m] * from_bottom
            at_top.append(incident * (1 + g_up) / (1 - g_down * g_up * damping[m] * damping[m]))
        te_source = at_top[0] * (0.5 / u[m])
        tm_source = at_top[1] * u[m] / (2 * self.eps[m])
        # (TE, TM) voltage at each upper level per volt at the top of layer m
        gain = np.empty((2, len(self.height) - first, k.size), complex)
        passed = [1.0, 1.0]
        for n in range(m + 1, self.layer[-1] + 1):
            upper = np.nonzero(self.layer == n)[0]
            z = self.height[upper][:, None]
            rising, falling = np.exp(-u[n] * z), np.exp(-u[n] * (self.thickness[n] - z))
            for mode in (0, 1):
                g_up = up[n][mode]
                scale = passed[mode] / (1 + g_up * damping[n] * damping[n])
                gain[mode, upper - first] = (rising + g_up * damping[n] * falling) * scale
                passed[mode] = damping[n] * (1 + g_up) * scale
        slow = (self.k0 / k) ** 2
        for o, i in enumerate(levels):
            te, tm = te_source[o] * gain[0], tm_source[o] * gain[1]
            rows = slice(first_pair[i] + first - i, first_pair[i + 1])
            out[0, rows] = te
            out[1, rows] = tm / k**2 + slow * te

    def _subtract_static(self, out, k, u):
        """Take the closed-form parts that `_same_layer` and `_layers_above` left in out of the spectra."""
        across = np.nonzero(self.layer[self.lower] != self.layer[self.upper])[0]
        if len(across):
            ux = np.sqrt(k * k - self.k_image[across, None] ** 2)
            waves = [(self.dz, self.c_direct), *zip(self.image_distance, self.c_image)]
            for distance, factor in waves:
                out[:, across] -= factor[:, across, None] * (np.exp(-ux * distance[across, None]) * 0.5 / ux)
        for p in self.on_interface:
            # the closed form uses the mean wavenumber: add 1 / (2 u) - 1 / (2 ux) without cancellation
            layer = self.layer[self.lower[p]]
            k2_layer = self.eps[layer] * self.k0**2
            k2_mean = self.k_direct[:, p, None] ** 2
            ux = np.sqrt(k * k - k2_mean)
            difference = 0.5 * (k2_mean - k2_layer) * -1 / (u[layer] * ux * (u[layer] + ux))
            out[:, p] += self.c_direct[:, p, None] * difference

    def measured_decay(self, rho_max, accuracy):
        """General case: D such that beyond k = ln(1 / accuracy) / D the remainder is at most 3 accuracy of
        the direct wave, measured at PATH_FREQ or above. None if the remainder reaches too far."""
        high = self.subset(slice(None))
        high.k0 = max(self.k0, 2 * np.pi * PATH_FREQ / C0)
        high.eps = self.eps.real + 1j * self.eps.imag * self.k0 / high.k0  # same conductivity
        high._build_pairs()
        k = np.geomspace(30 / rho_max, 5e4 / rho_max, 90)
        size = 2 * k * abs(high.remainder(k.astype(complex))) / abs(high.c_direct)[..., None]
        large = np.nonzero(size.max((0, 1)) > 3 * accuracy)[0]
        if len(large) and large[-1] == len(k) - 1:
            return None
        return np.log(1 / accuracy) / k[large[-1] + 1 if len(large) else 0]

    def static_factors(self):
        """(2, P) factors c of the part c / (4 pi R) that the solver integrates in closed form (A, V)."""
        c = self.c_direct.copy()
        if self.general:
            # images at the distance of the direct wave: the upper level lies on the interface
            c += (self.c_image * self.coincident_images()[:, None]).sum(0)
        else:
            # same choice as LayeredGreens: read off the spectrum at a large but finite wavenumber
            eps, dz, k02 = self.eps[self.layer[0]], self.dz, self.k0**2
            k = np.minimum(15 / self.thinnest, 600 / np.maximum(dz, 1e-12))
            u_air, u = np.sqrt(k**2 - k02 + 0j), np.sqrt(k**2 - eps * k02 + 0j)
            c = np.where(dz > 0, u_air / u * np.exp((eps - 1) * k02 / (u_air + u) * dz) * c, c)
        return np.where(abs(c.imag) < 1e-9 * abs(c), c.real, c).astype(complex)

    def coincident_images(self):
        """(2, P) bool: images as far away as the source itself."""
        return abs(self.image_distance - self.dz) < COINCIDENT

    def all_nearest_images(self):
        """`GreenTable.nearest_image`: over all interfaces, and over all pairs of them between which the wave goes once
        up and down. Images that coincide with the source belong to the direct wave and do not count."""
        plane = np.r_[0, np.cumsum(self.thickness)]
        down, up = (abs(reflection).max(0) for reflection in self._static_reflections())
        strength = np.r_[down, up[-1]]
        level_z = np.empty(len(self.level_z))
        level_z[self.order] = self.level_z
        low, high = np.minimum(level_z[:, None], level_z), np.maximum(level_z[:, None], level_z)
        nearest = np.full(low.shape, np.inf)
        paths = [(np.maximum(low - z, z - high), s) for z, s in zip(plane, strength)]
        paths += [(np.where((above > low - COINCIDENT) & (below < high + COINCIDENT), above - below, 0), s * t)
                  for k, (above, s) in enumerate(zip(plane, strength)) for below, t in zip(plane[:k], strength)]
        for detour, factor in paths:
            if factor > WEAK_IMAGE:
                nearest = np.where(detour > COINCIDENT, np.minimum(nearest, high - low + 2 * detour), nearest)
        return nearest


# ---------------------------------------------------------------- once per frequency
def _wave(R, k, pole):
    """(exp(-jkR) - pole) / (4 pi R) and its derivative by R; pole = 1 removes the singularity at R = 0."""
    x = -1j * k * R
    e = np.exp(x)
    safe = np.where(R > 0, R, 1.0)
    value = (e - pole) / safe
    slope = (x * e - e + pole) / safe**2
    small = (abs(x) < 0.03) & (np.broadcast_to(pole, x.shape) == 1)
    if small.any():  # power series, the differences above cancel
        y = x[small]
        jk = -1j * np.broadcast_to(k, x.shape)[small]
        value[small] = jk * (1 + y * (1/2 + y * (1/6 + y * (1/24 + y * (1/120 + y/720)))))
        slope[small] = jk * jk * (1/2 + y * (1/3 + y * (1/8 + y * (1/30 + y/144))))
    return value / FOUR_PI, slope / FOUR_PI


def _transform_remainder(layers, path):
    """Remainder of A and V at the table nodes: values and derivatives by node number, each (2, P, n + 1)."""
    n_pairs, split, n_cheb = len(layers.lower), path.n_complex, CHEBYSHEV_NODES
    spectrum = layers.remainder(path.k).reshape(2 * n_pairs, -1)
    out = np.empty((2, 2 * n_pairs, path.n + 1), complex)
    # values and slopes, first the real parts of all pairs, then the imaginary parts
    parts = np.empty((2, 4 * n_pairs, path.n + 1))
    with one_blas_thread():  # more only burn processor time on these small products
        at_distances = path.to_rho_complex @ spectrum[:, :split].T
        # real matrix times complex spectrum: as a product of real matrices
        real_part = np.ascontiguousarray(spectrum[:, split:].T).view(float)
        at_distances = at_distances + (path.to_rho_real @ real_part).view(complex)
        samples = np.concatenate([at_distances.real, at_distances.imag], 1).T.copy()
        for number, (start, stop, to_values, to_slopes) in enumerate(path.pieces):
            piece = samples[:, number * n_cheb:(number + 1) * n_cheb]
            np.matmul(piece, to_values, out=parts[0, :, start:stop])
            np.matmul(piece, to_slopes, out=parts[1, :, start:stop])
    out.real = parts[:, :2 * n_pairs]
    out.imag = parts[:, 2 * n_pairs:]
    value, slope = out.reshape(2, 2, n_pairs, -1)
    return value, slope


def _add_closed_waves(layers, path, c, value, slope):
    """Add the direct wave and the images, less the static part c / (4 pi R), to `value` and `slope`."""
    n_pairs = len(layers.lower)
    rho2 = path.rho**2
    chain = 2 * path.root * path.root[1] * path.rho  # R dR / d(node number)
    waves = [(layers.dz, layers.c_direct, layers.k_direct, np.ones(n_pairs))]
    if layers.general:
        k_image = np.stack([layers.k_image, layers.k_image])
        poles = layers.coincident_images().astype(float)
        waves += [(d, f, k_image, pole) for d, f, pole in zip(layers.image_distance, layers.c_image, poles)]
    for distance, factor, k, pole in waves:
        # many pairs share distance and wavenumber: compute each wave once
        distance, pole, k = np.r_[distance, distance], np.r_[pole, pole], k.ravel()
        rounded = np.round(np.stack([distance * 1e13, k.real * 1e3, k.imag * 1e3, pole]))
        _, first, which = np.unique(rounded, axis=1, return_index=True, return_inverse=True)
        which = which.reshape(2, n_pairs)
        R = np.sqrt(rho2 + distance[first, None] ** 2)
        wave, wave_slope = _wave(R, k[first, None], pole[first, None])
        wave_slope *= chain / np.where(R > 0, R, 1)
        value += factor[..., None] * wave[which]
        slope += factor[..., None] * wave_slope[which]
        if not layers.general:
            # the static factor differs slightly from the one of the direct wave
            rest = (layers.c_direct - c)[..., None]
            static = 1 / (FOUR_PI * np.where(R > 0, R, np.inf))
            value += rest * static[which]
            slope -= rest * (chain * static / np.where(R > 0, R * R, 1))[which]


def _add_ground_loss(layers, path, value, slope):
    """Add the conductor loss of the ground plane to A, to first order in its surface impedance."""
    h = (layers.level_z[layers.lower] + layers.level_z[layers.upper])[:, None]
    r2 = path.rho**2 + h * h
    factor = layers.ground_impedance * h / (2 * np.pi)
    value[0] += factor * r2**-1.5
    slope[0] -= 3 * factor * r2**-2.5 * (2 * path.root * path.root[1] * path.rho)


def _cubics(value, slope):
    """Cubic Hermite polynomials per step, (P, n, 8) in the layout of GreenTable.smooth."""
    _, n_pairs, n_nodes = value.shape
    out = np.empty((n_pairs, n_nodes - 1, 8), complex)
    rise = np.diff(value)
    left, right = slope[..., :-1], slope[..., 1:]
    for o in (0, 1):
        out[..., o] = value[o, :, :-1]
        out[..., 2 + o] = left[o]
        out[..., 4 + o] = 3 * rise[o] - 2 * left[o] - right[o]
        out[..., 6 + o] = left[o] + right[o] - 2 * rise[o]
    return out


def _estimate_error(layers, path, transformed, c, value, cubics):
    """Largest relative error: second integration path at a few distances, interpolation between the nodes.

    transformed: remainder at the nodes path.check_nodes from the first path, (2, P, nodes)."""
    top = len(layers.height) - 1
    levels = np.unique([0, top, int(layers.margin.argmin())] if layers.general else [0, top])
    few = layers.subset(levels)
    spectrum = few.remainder(path.check_k).reshape(2 * len(few.lower), -1)
    second = (path.check_to_rho @ spectrum.T).T.reshape(2, len(few.lower), -1)
    wanted = zip(levels[few.lower], levels[few.upper])
    pairs = np.array([np.nonzero((layers.lower == i) & (layers.upper == j))[0][0] for i, j in wanted])
    rho2 = path.rho**2
    static = c[..., None] / (FOUR_PI * np.sqrt(np.maximum(rho2, rho2[1] / 4) + layers.dz[:, None] ** 2))
    kernel = np.maximum(abs(value + static), 0.01 * abs(static))
    integration = abs(second - transformed[:, pairs]) / kernel[:, pairs][..., path.check_nodes]
    jump = np.diff(np.moveaxis(cubics[..., 6:], -1, 0))  # of the third derivative, from step to step
    interpolation = abs(jump) / 64 / kernel[..., 1:-1]
    return float(max(integration.max(), interpolation.max()))


def _compute_table(layers, path, tube_sections, limit):
    """GreenTable of one frequency. The error is estimated if the frequency lies outside the range already
    checked on this path; a passed check (error below `limit`) extends that range."""
    value, slope = _transform_remainder(layers, path)
    checked = path.checked
    check = checked is None or not checked[0] <= layers.freq <= checked[1]
    transformed = value[..., path.check_nodes].copy() if check else None
    c = layers.static_factors()
    _add_closed_waves(layers, path, c, value, slope)
    if layers.ground_impedance:
        _add_ground_loss(layers, path, value, slope)
    cubics = _cubics(value, slope)
    if check:
        error = _estimate_error(layers, path, transformed, c, value, cubics)
        if error < limit:
            low, high, worst = checked or (layers.freq, layers.freq, error)
            path.checked = min(layers.freq, low), max(layers.freq, high), max(error, worst)
    else:
        error = checked[2]
    # back to the level order of the caller, both halves of the symmetric matrices
    n_levels = len(layers.height)
    i, j = layers.order[layers.lower], layers.order[layers.upper]
    smooth = np.empty((n_levels, n_levels, *cubics.shape[1:]), complex)
    cA, cV, dz = (np.empty((n_levels, n_levels), kind) for kind in (complex, complex, float))
    for matrix, per_pair in ((smooth, cubics), (cA, c[0]), (cV, c[1]), (dz, layers.dz)):
        matrix[j, i] = per_pair
        matrix[i, j] = per_pair
    return GreenTable(2 * np.pi * layers.freq, smooth, 1 / path.root[1], cA, cV, dz, tube_sections, error,
                      layers.all_nearest_images())


class TableMaker:
    """Makes the GreenTable of any frequency for one stack and one set of metal levels.

    stack    : mom25d Stackup, or a callable freq -> Stackup for frequency-dependent materials
    levels   : names of the metal levels, in the order of the table
    rho_max  : largest horizontal distance [m]
    accuracy : relative size at which the spectral integrals are cut off; a table is accepted if its
               estimated error is below 10 times this value. Above about 1e-6 the estimate, which samples only
               a few distances, can be more than ten times too small

    Calls are thread safe. Integration paths and Bessel tables are kept in the object and reused over
    frequency. Asking for the lowest and the highest frequency first saves error checks for all others."""

    def __init__(self, stack, levels, rho_max, accuracy=1e-7):
        self._stack = stack if callable(stack) else lambda freq: stack
        self.levels = list(levels)
        self.rho_max = rho_max
        self.accuracy = accuracy
        self._paths = {}
        self._decays = {}
        self._lock = threading.Lock()

    def __call__(self, freq):
        """GreenTable at the frequency freq [Hz]."""
        stack = self._stack(freq)
        limit = 10 * self.accuracy
        layers = None if stack.planes else self._layers(stack, freq)
        if layers is not None and layers.decay is None:
            warnings.warn("a dielectric layer is so thin, or a metal so close to one, that the Green's functions are "
                          "sampled from LayeredGreens, which takes much longer; join very thin layers with their "
                          "neighbours")
        elif layers is not None:
            for refinement in range(REFINEMENTS):
                path = self._path(layers, refinement)
                table = _compute_table(layers, path, stack.via_sections(freq), limit)
                if table.error < limit:
                    return table
            warnings.warn(f"Green's function table: estimated error {table.error:.1e} at "
                          f"{freq / 1e9:g} GHz, using LayeredGreens instead")
        ground = _ground_impedance(stack, freq)
        greens = make_greens(freq, stack, self.rho_max, zs_ground=ground, levels=self.levels)
        table = GreenTable.from_layered(greens, self.rho_max)
        if layers is not None:
            table.nearest_image = layers.all_nearest_images()
        return table

    def _layers(self, stack, freq):
        """The stack at one frequency; its `decay` is None if the spectrum reaches too far for the fast path."""
        layers = _Layers(stack, self.levels, freq, self.rho_max)
        if layers.general:
            key = layers.key(), max(layers.k0, 2 * np.pi * PATH_FREQ / C0)
            with self._lock:
                if key not in self._decays:
                    self._decays[key] = layers.measured_decay(self.rho_max, self.accuracy)
                layers.decay = self._decays[key]
        return layers

    def _path(self, layers, refinement):
        """Path for this stack: one for all frequencies up to PATH_FREQ, beyond that renewed every octave."""
        steps = NODES * (1e-7 / self.accuracy) ** 0.25  # the interpolation error falls with the fourth power
        steps *= np.sqrt(self.rho_max / min(layers.decay, layers.nearest_image))
        n = min(MAX_NODES, 2**refinement * max(MIN_NODES, int(np.ceil(steps))))
        needed = layers.k0 * max(1.0, np.sqrt(abs(layers.eps).max()))
        key = round(layers.decay * 1e12), n, refinement, layers.key()
        with self._lock:
            path = self._paths.get(key)
            if path is None or path.k_poles < needed:
                k0 = 2 * np.pi * PATH_FREQ / C0
                while k0 < layers.k0:
                    k0 *= 2
                k_poles = max(needed, 1.1 * k0 * np.sqrt(max(1.0, layers.eps.real.max())))
                path = _Path(self.rho_max, layers.decay, k_poles, n, self.accuracy * 1e-2**refinement,
                             1 + 0.5 * refinement)
                self._paths[key] = path
        return path
