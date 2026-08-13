

import numpy as np
import scipy.sparse as sp


def make_constraint_matrix(n, m, density=None, random_state=None):
    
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
        
        A[i, col] += 0.01 + rng.random() * 0.01

    return A.tocsr(), B_cols, C_cols


if __name__ == "__main__":
    A, B_cols, C_cols = make_constraint_matrix(20, 5, random_state=0)
    print("A shape:", A.shape)
    print("B_cols (randomised positions):", B_cols)
    print("nnz:", A.nnz, " sparsity:", round(1 - A.nnz / (A.shape[0]*A.shape[1]), 3))
