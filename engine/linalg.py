"""Pure-Python small-matrix linear algebra routines for EKF updates."""
from __future__ import annotations

Matrix = list[list[float]]
Vector = list[float]


def zeros(rows: int, cols: int) -> Matrix:
    """Return a rows x cols zero matrix."""
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int, scale: float = 1.0) -> Matrix:
    """Return an n x n scaled identity matrix."""
    m = zeros(n, n)
    for i in range(n):
        m[i][i] = scale
    return m


def mat_copy(a: Matrix) -> Matrix:
    """Return a deep copy of matrix a."""
    return [row[:] for row in a]


def transpose(a: Matrix) -> Matrix:
    """Return transpose of matrix a."""
    if not a:
        return []
    rows = len(a)
    cols = len(a[0])
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def mat_add(a: Matrix, b: Matrix) -> Matrix:
    """Return matrix sum a + b."""
    rows = len(a)
    cols = len(a[0]) if rows else 0
    return [[a[r][c] + b[r][c] for c in range(cols)] for r in range(rows)]


def mat_sub(a: Matrix, b: Matrix) -> Matrix:
    """Return matrix difference a - b."""
    rows = len(a)
    cols = len(a[0]) if rows else 0
    return [[a[r][c] - b[r][c] for c in range(cols)] for r in range(rows)]


def mat_mul(a: Matrix, b: Matrix) -> Matrix:
    """Return matrix product a @ b."""
    rows_a = len(a)
    cols_a = len(a[0]) if rows_a else 0
    cols_b = len(b[0]) if b else 0
    out = zeros(rows_a, cols_b)
    for i in range(rows_a):
        row_a = a[i]
        row_out = out[i]
        for k in range(cols_a):
            aik = row_a[k]
            if aik == 0.0:
                continue
            row_b = b[k]
            for j in range(cols_b):
                row_out[j] += aik * row_b[j]
    return out


def mat_vec(a: Matrix, v: Vector) -> Vector:
    """Return matrix-vector product a @ v."""
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def mat_inv(a: Matrix, jitter: float = 1e-9) -> Matrix:
    """Invert square matrix using Gauss-Jordan elimination with partial pivoting.

    Adds small diagonal jitter if a pivot is near-zero so EKF covariance
    updates never fail on near-singular matrices.
    """
    n = len(a)
    if n == 0:
        return []
    aug = [a[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for col in range(n):
        # Find pivot row
        pivot_row = col
        pivot_abs = abs(aug[col][col])
        for r in range(col + 1, n):
            val = abs(aug[r][col])
            if val > pivot_abs:
                pivot_abs = val
                pivot_row = r
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        if abs(pivot) < 1e-12:
            # Apply small regularization jitter of the original sign
            pivot = jitter if pivot >= 0.0 else -jitter
            aug[col][col] = pivot

        inv_pivot = 1.0 / pivot
        row_col = aug[col]
        for j in range(2 * n):
            row_col[j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(2 * n):
                row_r[j] -= factor * row_col[j]

    return [row[n:] for row in aug]
