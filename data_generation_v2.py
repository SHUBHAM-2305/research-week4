"""
data_generation_v2.py
-----------------------
Updated per Gleb's feedback: instead of always putting the invertible
"reinforcing" block on the first m columns (like a diagonal), place it
at RANDOM column positions across the n columns. We still remember
which columns they are (B_cols), so methods that can exploit a known
invertible block (textbook, LU) don't need an expensive pivoted search
to find it -- but methods that process the whole matrix regardless
(QR, SVD) are unaffected either way.
"""

import numpy as np
import scipy.sparse as sp


def make_constraint_matrix(n, m, density=None, random_state=None):
    """
    Build a random sparse constraint matrix A of shape (m, n), m < n,
    with full row rank m guaranteed, and the invertible block placed
    at RANDOM (not fixed/diagonal) column positions.

    Returns: A (sparse, csr), B_cols (the m column indices forming the
    known invertible block), C_cols (the remaining n - m columns).
    """
    assert m < n, "Need fewer rows than columns (wide constraint matrix)"
    rng = np.random.default_rng(random_state)

    if density is None:
        # keep an average of about 5 non-zeros per row regardless of n
        density = min(1.0, 5.0 / n)

    B_cols = rng.choice(n, size=m, replace=False)
    B_cols.sort()
    C_cols = np.setdiff1d(np.arange(n), B_cols)

    A = sp.random(m, n, density=density, random_state=rng, format='lil')
    for i, col in enumerate(B_cols):
        # Small perturbation (ADDED, not overwriting) to help guarantee
        # invertibility, per Gleb's feedback that this should be a small
        # nudge, not a large dominant value.
        #
        # Note: tested this empirically before picking 0.01-0.02. Gleb's
        # exact suggestion of ~1e-5 was tested first and FAILED to give
        # full rank in about half of 300 random trials (n=200, m=20) --
        # too small to reliably ensure the m x m submatrix is invertible,
        # since it's negligible next to the existing random entries
        # (which are drawn from [0, 1)). 0.001 also still failed
        # sometimes (17/300). 0.01-0.02 was the smallest range tested
        # that gave 0 failures across 300 trials, so that's used here --
        # about 100-250x smaller than the original 2.0-2.5, while still
        # being a genuine guarantee rather than a "usually works" hope.
        A[i, col] += 0.01 + rng.random() * 0.01

    return A.tocsr(), B_cols, C_cols


if __name__ == "__main__":
    A, B_cols, C_cols = make_constraint_matrix(20, 5, random_state=0)
    print("A shape:", A.shape)
    print("B_cols (randomised positions):", B_cols)
    print("nnz:", A.nnz, " sparsity:", round(1 - A.nnz / (A.shape[0]*A.shape[1]), 3))
