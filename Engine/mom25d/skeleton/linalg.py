"""Dense linear algebra of one box of the tree, as numba functions that run without the GIL.

All box matrices are complex symmetric (S = S^T, not Hermitian), stored by columns, and only their
lower triangle is valid. A box is eliminated by S = L L^T with the plain transpose: the unknowns that
drop out come first, and what is left behind them is the Schur complement that the parent box takes.
The Green's functions make S well behaved in the given order, so there is no pivoting; `eliminate`
returns the smallest pivot ratio instead, and `choose_pivots` picks the potentials that are safe.

BLAS and LAPACK from numba code
-------------------------------
The linear algebra that numba offers has neither the symmetric update nor the triangular solve, and it
copies matrices that are parts of larger ones. scipy however publishes the addresses of the routines it is
linked with (`scipy.linalg.cython_blas`, `cython_lapack`). Each address is registered with LLVM under
a name of our own ("mom25d_cgemm", ...), and the compiled code calls that name. Arguments follow the
Fortran convention: every one is a pointer, so each wrapper puts its integers and characters into one
small int32 array (a character is its ASCII code; on little-endian machines the first byte is the
letter) and passes addresses inside it.

The names must never change. numba keeps the machine code on disk (`cache=True`), and that code holds
only the names; the addresses differ from process to process and are filled in when the code is loaded.
Code cached under an old name would not load any more. For the same reason this module has to be
imported before cached code that uses it is loaded; the import in the calling module ensures that. numba
also does not notice that a function called from another file has changed: after editing this file, delete
the `__pycache__` folder of the package.
"""

import llvmlite.binding as ll
import numba as nb
import numpy as np
from numba import types
from numba.extending import get_cython_function_address, overload

# LLVM vectorises a loop over several arrays only after checking at run time that they do not overlap,
# and gives up when that needs too many checks. The loops of `kernels` run over many arrays, so the
# limit is raised. It only matters while something is compiled, not for code from the cache.
ll.set_option("", "-runtime-memory-check-threshold=400")

BLOCK = 64  # columns per block of the factorisation
SHORTEST = 1e-2  # columns shorter than this part of the longest one are not scaled to length 1, see `skeleton`

_BLAS = ("cgemm", "zgemm", "sgemm", "dgemm", "csyrk", "zsyrk", "dsyrk", "ctrsm", "ztrsm", "dtrsm")
for _module, _names in (("cython_blas", _BLAS), ("cython_lapack", ("dpstrf",))):
    for _name in _names:
        ll.add_symbol("mom25d_" + _name, get_cython_function_address("scipy.linalg." + _module, _name))


def _external(name, n_arguments):
    """The registered routine as something numba code can call: all arguments are addresses."""
    return types.ExternalFunction("mom25d_" + name, types.void(*[types.uintp] * n_arguments))


# routine for the number type of the result
_GEMM = {types.complex64: _external("cgemm", 13), types.complex128: _external("zgemm", 13)}
_GEMM_REAL = {types.complex64: _external("sgemm", 13), types.complex128: _external("dgemm", 13)}
_SYRK = {types.complex64: _external("csyrk", 10), types.complex128: _external("zsyrk", 10)}
_TRSM = {types.complex64: _external("ctrsm", 11), types.complex128: _external("ztrsm", 11)}
_DSYRK = _external("dsyrk", 10)
_DTRSM = _external("dtrsm", 11)
_DPSTRF = _external("dpstrf", 9)

# lower or left, no transpose or non-unit diagonal, right, transpose, upper
_L, _N, _R, _T, _U = (ord(letter) for letter in "LNRTU")


# ---------------------------------------------------------------- wrappers
# Each wrapper is an empty Python function and its numba implementation. The arrays are stored by columns
# and may be parts of larger ones; the leading dimension is read from the stride. The last statement of
# each wrapper uses the argument arrays once more, otherwise numba would free them before the call.


def gemm_minus(trans_b, m, n, k, A, B, C):
    """C -= A B, or C -= A B^T with trans_b = 1; A is (m, k), C is (m, n)."""
    raise NotImplementedError("only for numba code")


def gemm_real(m, n, k, A, X, C):
    """C = A X with a real matrix X (float32 for complex64, else float64); A is (m, k), C is (m, n)."""
    raise NotImplementedError("only for numba code")


def syrk_minus(n, k, A, C):
    """C -= A A^T, lower triangle only; A is (n, k)."""
    raise NotImplementedError("only for numba code")


def trsm_right(m, n, L, B):
    """B = B L^-T with the lower triangular L (n, n); B is (m, n)."""
    raise NotImplementedError("only for numba code")


def trsm_left(transposed, n, k, L, B):
    """B = L^-1 B, or L^-T B with transposed = 1; L (n, n) is lower triangular, B is (n, k)."""
    raise NotImplementedError("only for numba code")


def gemm_minus_left(m, n, k, A, B, C):
    """C -= A^T B; A is (k, m), B is (k, n), C is (m, n)."""
    raise NotImplementedError("only for numba code")


@overload(gemm_minus)
def _gemm_minus(trans_b, m, n, k, A, B, C):
    routine = _GEMM[C.dtype]

    def impl(trans_b, m, n, k, A, B, C):
        lda = A.strides[1] // A.itemsize
        ldb = B.strides[1] // B.itemsize
        ldc = C.strides[1] // C.itemsize
        ints = np.array([m, n, k, lda, ldb, ldc, _N, _T if trans_b else _N], np.int32)
        factors = np.empty(2, C.dtype)
        factors[0] = -1
        factors[1] = 1
        p = ints.ctypes.data
        f = factors.ctypes.data
        routine(p + 24, p + 28, p, p + 4, p + 8, f, A.ctypes.data, p + 12, B.ctypes.data, p + 16,
                f + factors.itemsize, C.ctypes.data, p + 20)
        factors[0] = ints[0]

    return impl


@overload(gemm_real)
def _gemm_real(m, n, k, A, X, C):
    routine = _GEMM_REAL[C.dtype]

    def impl(m, n, k, A, X, C):
        # a complex column is a real column of twice the length
        lda = 2 * (A.strides[1] // A.itemsize)
        ldx = X.strides[1] // X.itemsize
        ldc = 2 * (C.strides[1] // C.itemsize)
        ints = np.array([2 * m, n, k, lda, ldx, ldc, _N], np.int32)
        factors = np.empty(2, X.dtype)
        factors[0] = 1
        factors[1] = 0
        p = ints.ctypes.data
        f = factors.ctypes.data
        routine(p + 24, p + 24, p, p + 4, p + 8, f, A.ctypes.data, p + 12, X.ctypes.data, p + 16,
                f + factors.itemsize, C.ctypes.data, p + 20)
        factors[0] = ints[0]

    return impl


@overload(syrk_minus)
def _syrk_minus(n, k, A, C):
    routine = _SYRK[C.dtype]

    def impl(n, k, A, C):
        lda = A.strides[1] // A.itemsize
        ldc = C.strides[1] // C.itemsize
        ints = np.array([n, k, lda, ldc, _L, _N], np.int32)
        factors = np.empty(2, C.dtype)
        factors[0] = -1
        factors[1] = 1
        p = ints.ctypes.data
        f = factors.ctypes.data
        routine(p + 16, p + 20, p, p + 4, f, A.ctypes.data, p + 8, f + factors.itemsize, C.ctypes.data,
                p + 12)
        factors[0] = ints[0]

    return impl


@overload(trsm_right)
def _trsm_right(m, n, L, B):
    routine = _TRSM[B.dtype]

    def impl(m, n, L, B):
        ldl = L.strides[1] // L.itemsize
        ldb = B.strides[1] // B.itemsize
        ints = np.array([m, n, ldl, ldb, _R, _L, _T, _N], np.int32)
        factor = np.empty(1, B.dtype)
        factor[0] = 1
        p = ints.ctypes.data
        routine(p + 16, p + 20, p + 24, p + 28, p, p + 4, factor.ctypes.data, L.ctypes.data, p + 8,
                B.ctypes.data, p + 12)
        factor[0] = ints[0]

    return impl


@overload(trsm_left)
def _trsm_left(transposed, n, k, L, B):
    routine = _TRSM[B.dtype]

    def impl(transposed, n, k, L, B):
        ldl = L.strides[1] // L.itemsize
        ldb = B.strides[1] // B.itemsize
        ints = np.array([n, k, ldl, ldb, _L, _L, _T if transposed else _N, _N], np.int32)
        factor = np.empty(1, B.dtype)
        factor[0] = 1
        p = ints.ctypes.data
        routine(p + 16, p + 20, p + 24, p + 28, p, p + 4, factor.ctypes.data, L.ctypes.data, p + 8,
                B.ctypes.data, p + 12)
        factor[0] = ints[0]

    return impl


@overload(gemm_minus_left)
def _gemm_minus_left(m, n, k, A, B, C):
    routine = _GEMM[C.dtype]

    def impl(m, n, k, A, B, C):
        lda = A.strides[1] // A.itemsize
        ldb = B.strides[1] // B.itemsize
        ldc = C.strides[1] // C.itemsize
        ints = np.array([m, n, k, lda, ldb, ldc, _T, _N], np.int32)
        factors = np.empty(2, C.dtype)
        factors[0] = -1
        factors[1] = 1
        p = ints.ctypes.data
        f = factors.ctypes.data
        routine(p + 24, p + 28, p, p + 4, p + 8, f, A.ctypes.data, p + 12, B.ctypes.data, p + 16,
                f + factors.itemsize, C.ctypes.data, p + 20)
        factors[0] = ints[0]

    return impl


def real_like(X, S):
    """The float32 matrix X in the real precision that belongs to the complex array S."""
    raise NotImplementedError("only for numba code")


@overload(real_like)
def _real_like(X, S):
    if S.dtype == types.complex64:
        return lambda X, S: X
    return lambda X, S: X.astype(np.float64)


# ---------------------------------------------------------------- elimination
@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _factor_block(A, n, before):
    """A = L L^T in place for one diagonal block, lower triangle. before: absolute values of the
    diagonal before anything was eliminated. Returns the smallest ratio |pivot| / before."""
    smallest = 1e30
    for j in range(n):
        pivot = A[j, j]
        smallest = min(smallest, abs(pivot) / max(before[j], 1e-30))
        r = 1 / np.sqrt(pivot)
        A[j, j] = pivot * r
        for i in range(j + 1, n):
            A[i, j] *= r
        for k in range(j + 1, n):
            c = A[k, j]
            for i in range(k, n):
                A[i, k] -= A[i, j] * c
    return smallest


@nb.njit(cache=True, nogil=True)
def eliminate(S, n, e):
    """Eliminates the first e unknowns of S (n, n) in place, block by block (left-looking).

    Afterwards the first e columns hold L, and S[e:, e:] is the Schur complement (lower triangle).
    Returns the smallest ratio of a pivot to the diagonal entry it came from: a small one means that
    digits were lost. A pivot of exactly 0 raises ZeroDivisionError (complex division in numba does so
    with every error_model)."""
    before = np.empty(e)
    for i in range(e):
        before[i] = abs(S[i, i])
    smallest = 1e30
    for j in range(0, e, BLOCK):
        b = min(BLOCK, e - j)
        if j:
            gemm_minus(1, n - j, b, j, S[j:, :], S[j:, :], S[j:, j:])
        smallest = min(smallest, _factor_block(S[j:, j:], b, before[j:]))
        if n > j + b:
            trsm_right(n - j - b, b, S[j:, j:], S[j + b:, j:])
    if n > e and e:
        syrk_minus(n - e, e, S[e:, :], S[e:, e:])
    return smallest


@nb.njit(cache=True, nogil=True)
def copy_rest(S1, n, e, K):
    """Copies the Schur complement (lower triangle) out of the eliminated box matrix S1 (flat, by
    columns) into K, a flat array of (n - e)^2 numbers, also by columns."""
    m = n - e
    for j in range(m):
        q = (e + j) * n + e
        for i in range(j, m):
            K[j * m + i] = S1[q + i]


# ---------------------------------------------------------------- change of unknowns before the elimination
@nb.njit(cache=True, nogil=True)
def _symmetric_columns(S, a, na, n, W):
    """W[i, j] = S[i, a[j]] for all n rows, read from the lower triangle. The part above the diagonal
    lies in rows of S; it is read in strips of 16 so that the strides stay in the cache."""
    for j in range(na):
        p = a[j]
        for i in range(p, n):
            W[i, j] = S[i, p]
    last = 0
    for j in range(na):
        last = max(last, a[j])
    for b in range(0, last, 16):
        for j in range(na):
            p = a[j]
            for i in range(b, min(b + 16, p)):
                W[i, j] = S[p, i]


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def condense(S, n, first, count, kept, n_kept, X, H):
    """Takes out of the unknowns first .. first + count - 1 what the kept ones already express.

    The rows and columns of these unknowns minus the combination X (n_kept, count) of the rows and
    columns `kept`: S <- C^T S C with C[kept, first + i] = -X[:, i]. Afterwards they couple to the rest
    of the structure only within the tolerance of the skeleton and can be eliminated. H: work space of
    (n + count) (n_kept + count) numbers."""
    o = 0
    W = H[o:o + n * n_kept].reshape(n_kept, n).T  # the kept columns
    o += n * n_kept
    Y = H[o:o + n * count].reshape(count, n).T  # W X
    o += n * count
    Z = H[o:o + count * n_kept].reshape(n_kept, count).T  # rows `kept` of Y, transposed
    o += count * n_kept
    V = H[o:o + count * count].reshape(count, count).T  # X^T S[kept, kept] X
    _symmetric_columns(S, kept, n_kept, n, W)
    gemm_real(n, count, n_kept, W, X, Y)
    for j in range(n_kept):
        p = kept[j]
        for i in range(count):
            Z[i, j] = Y[p, i]
    gemm_real(count, count, n_kept, Z, X, V)
    # left of the diagonal block (strips of 16 columns, because Y is read across its columns)
    for c in range(0, first, 16):
        for i in range(count):
            for k in range(c, min(c + 16, first)):
                S[first + i, k] -= Y[k, i]
    # diagonal block and everything below it
    for j in range(count):
        c = first + j
        for i in range(j, count):
            S[first + i, c] -= Y[first + i, j] + Y[c, i] - V[i, j]
        for i in range(first + count, n):
            S[i, c] -= Y[i, j]


@nb.njit(cache=True, nogil=True)
def merge(S, n, f1, f2):
    """Adds row and column f2 to f1: S <- C^T S C with C[f2, f1] = 1. Afterwards f1 is the common
    potential of two conductor pieces and f2 the difference between them."""
    v = np.empty(n, S.dtype)
    for i in range(f2):
        v[i] = S[f2, i]
    for i in range(f2, n):
        v[i] = S[i, f2]
    S[f1, f1] += 2 * v[f1] + v[f2]
    for i in range(f1):
        S[f1, i] += v[i]
    for i in range(f1 + 1, n):
        S[i, f1] += v[i]


@nb.njit(cache=True, nogil=True)
def reordered(Y, new):
    """Y[new, new] of a symmetric Y of which only the lower triangle is filled; the result is full."""
    m = len(new)
    Z = np.empty((m, m), Y.dtype).T
    for j in range(m):
        b = new[j]
        for i in range(m):
            a = new[i]
            Z[i, j] = Y[max(a, b), min(a, b)]
    return Z


# ---------------------------------------------------------------- which unknowns can go
@nb.njit(cache=True, nogil=True, error_model="numpy")
def choose_pivots(S, n, m, reference, threshold):
    """Marks those of the first m unknowns of S (n, n; lower triangle) that can be eliminated with a
    pivot larger than threshold * reference, largest ratio first. Returns 1 for unknowns that go and
    0 for those that must wait for a larger box. S is not changed."""
    A = np.empty((m, m), S.dtype)
    for j in range(m):
        for i in range(j, m):
            A[i, j] = S[i, j]
            A[j, i] = S[i, j]
    goes = np.zeros(m, np.int64)
    for _ in range(m):
        b = -1
        best = threshold
        for i in range(m):
            if not goes[i]:
                q = abs(A[i, i]) / reference[i]
                if q > best:
                    best = q
                    b = i
        if b < 0:
            break
        goes[b] = 1
        p = 1 / A[b, b]
        for j in range(m):
            if not goes[j]:
                c = A[j, b] * p
                if c != 0:
                    for i in range(m):
                        A[i, j] -= A[i, b] * c
    return goes


@nb.njit(cache=True, nogil=True)
def _solve_upper(k, r, ld, G, X):
    """X <- G[:k, :k]^-1 X for r columns, G upper triangular with leading dimension ld."""
    ints = np.array([k, r, ld, _L, _U, _N], np.int32)
    factor = np.array([1.0])
    p = ints.ctypes.data
    _DTRSM(p + 12, p + 16, p + 20, p + 20, p, p + 4, factor.ctypes.data, G.ctypes.data, p + 8,
           X.ctypes.data, p)
    factor[0] = ints[0]


@nb.njit(cache=True, nogil=True, error_model="numpy")
def skeleton(K, tol):
    """Interpolative decomposition of the real matrix K (m, n), float64, stored by columns.

    Returns (order, k, X): the columns order[:k] are kept, the others follow from them,
    K[:, order[k:]] = K[:, order[:k]] X up to tol relative to the length of each column.
    Pivoted Cholesky factorisation of K^T K with normalised columns: cheaper than a pivoted QR when K
    has many more rows than columns. tol enters squared, hence double precision.

    Columns much shorter than the longest one belong to unknowns that hardly act on the outside, such as
    the currents across a straight line. They keep their small length: scaled up to 1 their noise would
    look like information, one of them could be chosen as a kept column, and X would then hold numbers of
    1e5 that ruin the elimination in single precision."""
    m, n = K.shape
    G = np.empty((n, n)).T
    ints = np.array([n, m, 0, 0, _U, _T], np.int32)  # [2]: rank, [3]: info, both set by dpstrf
    factors = np.array([1.0, 0.0, tol * tol])
    p = ints.ctypes.data
    f = factors.ctypes.data
    length = np.empty(n)
    order = np.empty(n, np.int32)
    work = np.empty(2 * n)
    _DSYRK(p + 16, p + 20, p, p + 4, f, K.ctypes.data, p + 4, f + 8, G.ctypes.data, p)
    longest = 0.0
    for i in range(n):
        longest = max(longest, G[i, i])
    shortest = SHORTEST * np.sqrt(longest) if longest > 0 else 1.0
    for i in range(n):
        length[i] = max(np.sqrt(max(G[i, i], 0.0)), shortest)
    for j in range(n):
        for i in range(j + 1):
            G[i, j] /= length[i] * length[j]
    _DPSTRF(p + 16, p, G.ctypes.data, p, order.ctypes.data, p + 8, f + 16, work.ctypes.data, p + 12)
    k = ints[2]
    order -= 1  # LAPACK counts from 1
    X = np.empty((n - k, k)).T
    for j in range(n - k):
        for i in range(k):
            X[i, j] = G[i, k + j]
    if k and n > k:
        _solve_upper(k, n - k, n, G, X)
    for j in range(n - k):
        for i in range(k):
            X[i, j] *= length[order[k + j]] / length[order[i]]
    work[0] = ints[0] + factors[0]
    return order, k, X
