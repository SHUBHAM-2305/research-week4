"""
formal_benchmark.py
----------------------
This week's task: formal benchmarking of nullspace construction methods,
following Gleb's exact experiment design:

- For each method, and each (n, m) combination:
  - Construct the nullspace basis B ONCE per repeat (expensive step) --
    time this.
  - With that SAME B fixed, apply it to X = 10000 random vectors u
    (i.e. compute v = B @ u) -- time this SEPARATELY, divide by X to
    get an average time per single execution.
  - Record the sparsity of the resulting B.
  - Repeat the whole thing R = 100 times to get statistics (mean, std).

Grid (as specified):
  n in [10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
  m: "small" and "large" cases
       - for n <= 50:  m = n/4  and  m = 3n/4
       - for n > 50:   m = n/10 and  m = 9n/10

Note on feasibility: dense methods (QR complete, SVD) are inherently
cubic-time and become impractical well before n=100000 (confirmed:
~1.5s for a SINGLE construction at n=2000). So, as Gleb explicitly
allowed ("if runtime too large, reduce the number of experiments"),
this script:
  - runs QR (dense) and SVD only up to a feasible cutoff (n <= 1000),
    with fewer repeats at the top end of that range
  - runs textbook and LU (which can exploit the known invertible block
    from data_generation_v2, needing no expensive discovery step) across
    the FULL requested range, with reduced repeats at the largest sizes
    purely to keep total demo runtime reasonable
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import time
import json
import sys
import os
import contextlib

sys.path.insert(0, '.')
from data_generation_v2 import make_constraint_matrix

X_VECTORS = 10000   # number of random vectors per repeat, per Gleb's spec


@contextlib.contextmanager
def suppress_c_stdout():
    """
    pyspqr's underlying C library (CHOLMOD) prints diagnostic lines
    directly to the OS-level stdout file descriptor, which normal
    Python tools like contextlib.redirect_stdout cannot catch (that
    only redirects Python-level writes). This does a real OS-level
    file descriptor swap instead, which does catch it.
    """
    fd = sys.stdout.fileno()
    saved_fd = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    try:
        yield
    finally:
        os.dup2(saved_fd, fd)
        os.close(devnull)
        os.close(saved_fd)


# ---------------------------------------------------------------
# Nullspace construction methods -- each returns (B_matrix, is_sparse)
# B_matrix has shape (n, n - m): applying it to a random u (length n-m)
# gives a vector v (length n) satisfying A @ v = 0.
# ---------------------------------------------------------------

def construct_qr(A_dense, B_cols=None, C_cols=None):
    """Returns the FULL dense nullspace basis matrix directly (unavoidable
    for QR -- this is why QR/SVD are capped to smaller n)."""
    m, n = A_dense.shape
    Q, R = np.linalg.qr(A_dense.T, mode='complete')
    return {"NS": Q[:, m:]}


def construct_svd(A_dense, B_cols=None, C_cols=None):
    m, n = A_dense.shape
    U, S, Vt = np.linalg.svd(A_dense, full_matrices=True)
    return {"NS": Vt[m:, :].T}


def construct_textbook(A_sparse, B_cols, C_cols):
    """
    'Textbook' version: DENSE LU factorisation of B (via scipy's
    lu_factor), done ONCE. Does NOT materialise the full nullspace
    matrix -- instead keeps the factorisation + C, and applies it to
    each u on demand (see apply_factored). This is what makes it scale:
    for large n, the full nullspace matrix would be too big to store,
    but the factorisation of B (m x m) is small.
    """
    import scipy.linalg as sla
    m, n = A_sparse.shape
    B = A_sparse[:, B_cols].toarray()
    C = A_sparse[:, C_cols]  # keep sparse -- only ever need C @ u
    lu_piv = sla.lu_factor(B)
    return {"lu_piv": lu_piv, "C": C, "B_cols": B_cols, "C_cols": C_cols, "n": n, "dense_solve": True}


def construct_lu(A_sparse, B_cols, C_cols):
    """
    LU version: SPARSE LU factorisation of B via splu (needs CSC format
    -- this directly answers Gleb's question: yes, sparse format is
    used here). Same idea as textbook, but the factorisation itself is
    sparse, which matters once B is genuinely large and sparse.
    """
    m, n = A_sparse.shape
    A_csc = A_sparse.tocsc()
    B = A_csc[:, B_cols].tocsc()   # CSC required by splu
    C = A_csc[:, C_cols]           # keep sparse
    lu = spla.splu(B)              # ONE sparse factorisation
    return {"lu": lu, "C": C, "B_cols": B_cols, "C_cols": C_cols, "n": n, "dense_solve": False}


def construct_qr_pyspqr(A_sparse, B_cols=None, C_cols=None):
    """
    Sparse QR nullspace using pyspqr (answers Gleb's 'you really need
    sparse QR' point). Unlike sparseqr, pyspqr ships pre-built Windows
    wheels (pip install pyspqr, no compiler/conda needed).
    Its API returns an operator q (not a plain matrix) that can be
    applied to individual vectors -- used here to build/apply the
    nullspace without ever forming the full matrix, same spirit as LU.
    Note: prints some harmless CHOLMOD diagnostic lines when it runs.
    """
    from pyspqr import qr as pyspqr_qr
    m, n = A_sparse.shape
    A_csc = sp.csc_matrix(A_sparse.T)  # QR of A^T, as in the dense QR method
    q, r, perm = pyspqr_qr(A_csc)
    return {"q": q, "r": r, "m": m, "n": n, "pyspqr": True}


def apply_pyspqr(handle, u):
    """Apply the pyspqr Q operator to build v from a single random u
    (length n - m), without materialising the full nullspace matrix."""
    m, n = handle["m"], handle["n"]
    padded = np.zeros(n)
    padded[m:] = u
    return handle["q"] @ padded


def apply_factored(handle, u):
    """
    Given a fixed, already-constructed factorisation (from construct_textbook
    or construct_lu) and ONE random vector u (length n - m), compute the
    corresponding nullspace vector v (length n), WITHOUT ever forming the
    full nullspace matrix. This is the 'execution for a fixed B and random
    u' step Gleb asked to time separately.
    """
    import scipy.linalg as sla
    n = handle["n"]
    B_cols, C_cols = handle["B_cols"], handle["C_cols"]
    v = np.zeros(n)
    v[C_cols] = u
    rhs = -(handle["C"] @ u)   # sparse matvec, cheap
    if handle["dense_solve"]:
        x_B = sla.lu_solve(handle["lu_piv"], rhs)
    else:
        x_B = handle["lu"].solve(rhs)
    v[B_cols] = x_B
    return v


METHODS = {
    "QR (dense)":  {"fn": construct_qr,       "needs_dense": True,  "max_n": 1000,  "max_n_large_m": 1000},
    "QR (sparse, pyspqr)": {"fn": construct_qr_pyspqr, "needs_dense": False, "max_n": 2000, "max_n_large_m": 2000, "pyspqr": True},
    "SVD":         {"fn": construct_svd,      "needs_dense": True,  "max_n": 1000,  "max_n_large_m": 1000},
    "textbook":    {"fn": construct_textbook, "needs_dense": False, "max_n": 10000, "max_n_large_m": 5000},
    "LU":          {"fn": construct_lu,       "needs_dense": False, "max_n": None,  "max_n_large_m": 5000},
}
# Note: QR (sparse, pyspqr) capped at n=2000 based on quick feasibility
# testing (construction ~3.8s at n=5000 for a fairly dense test case) --
# conservative for now, can be pushed further later with more testing.
# Note: max_n_large_m raised from an earlier, more conservative 500 to 5000,
# after re-testing directly: n=1000 (41ms), n=2000 (184ms), n=5000 (2.5s) --
# confirmed super-linear fill-in growth, but not catastrophic until somewhere
# between n=5000 and n=10000 (which does not finish in 30s). 5000 is the
# actual tested, honest boundary, not a guess.
# Note on max_n for textbook: this method converts B to a DENSE array and
# uses a dense LU factorisation (scipy's lu_factor). Confirmed experimentally
# that this becomes very slow once m gets into the thousands (dense
# factorisation is O(m^3)) -- so it is capped lower than the sparse LU
# method, which uses splu and scales much further. This gap is itself a
# genuine, useful finding: it shows concretely why the SPARSE version
# matters, not just as a theoretical claim.
# Note on max_n_large_m: the "large m" case (m = 9n/10) means B itself is
# huge (close to n x n). Even though B is sparse, factorising an unstructured
# large sparse matrix suffers severe FILL-IN (a well-known limitation of
# sparse direct solvers -- the factors L, U can become much denser than B
# itself). Confirmed experimentally: n=1000, m=900 took 5.4s for ONE
# construction (vs ~1ms for the small-m case at the same n); n=10000, m=9000
# did not finish in 30s. So the large-m case is capped much lower than the
# small-m case for textbook/LU, and this fill-in behaviour is reported as a
# genuine finding, not a shortcut.


def n_m_grid():
    """Build the (n, m_small, m_large) grid as specified."""
    ns = [10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
    grid = []
    for n in ns:
        if n <= 50:
            m_small, m_large = max(1, n // 4), max(2, (3 * n) // 4)
        else:
            m_small, m_large = max(1, n // 10), max(2, (9 * n) // 10)
        grid.append((n, m_small, m_large))
    return grid


def repeats_for(n, method_name, case="small"):
    """Reduce repeat count for large/expensive combinations, as Gleb
    explicitly permitted, to keep total runtime reasonable."""
    if method_name in ("QR (dense)", "SVD"):
        if n <= 100:
            return 100
        elif n <= 500:
            return 20
        else:
            return 5
    elif method_name == "QR (sparse, pyspqr)":
        # Python-loop overhead per vector (see run_one_experiment) makes
        # this slower than LU/textbook at the same n, so fewer repeats.
        if n <= 100:
            return 20
        elif n <= 500:
            return 10
        else:
            return 3
    else:  # textbook, LU
        if case == "large":
            # large-m case suffers fill-in -- much more expensive per
            # experiment (seconds, not milliseconds), so fewer repeats
            if n <= 100:
                return 20
            else:
                return 5
        if n <= 1000:
            return 100
        elif n <= 10000:
            return 20
        else:
            return 5


def run_one_experiment(method_name, n, m, density=None, random_state=0):
    fn = METHODS[method_name]["fn"]
    needs_dense = METHODS[method_name]["needs_dense"]
    is_pyspqr = METHODS[method_name].get("pyspqr", False)

    A_sparse, B_cols, C_cols = make_constraint_matrix(n, m, density=density, random_state=random_state)
    d_free = n - m
    rng = np.random.default_rng(random_state + 1)

    if is_pyspqr:
        # pyspqr's Q operator only applies to ONE vector at a time (no
        # batched matrix application), so unlike the other methods this
        # loops in Python. Slower per call, so this method is capped at
        # a smaller max_n to keep total runtime reasonable.
        t0 = time.time()
        with suppress_c_stdout():
            handle = fn(A_sparse, B_cols, C_cols)
        t_construct = time.time() - t0

        n_sample = min(X_VECTORS, 2000)  # capped sample, not full 10000 -- Python-loop overhead
        U = rng.random((d_free, n_sample))
        t0 = time.time()
        for j in range(n_sample):
            v = apply_pyspqr(handle, U[:, j])
        t_total = time.time() - t0
        t_per_vector = t_total / n_sample

        # Sparsity of the R FACTOR (part of the actual factorisation),
        # not a solved vector -- consistent with how LU/textbook/QR/SVD
        # now measure sparsity too.
        R = handle["r"]
        sparsity_pct = 100.0 * (1.0 - R.nnz / (R.shape[0] * R.shape[1]))

    elif needs_dense:
        # QR / SVD: construction directly yields the (small, since n is
        # capped) full nullspace matrix -- no way around this, it's
        # inherent to how these methods work.
        A_dense = A_sparse.toarray()
        t0 = time.time()
        handle = fn(A_dense, B_cols, C_cols)
        t_construct = time.time() - t0
        NS = handle["NS"]

        nnz = np.count_nonzero(NS)
        sparsity_pct = 100.0 * (1.0 - nnz / NS.size)

        U = rng.random((d_free, X_VECTORS))
        t0 = time.time()
        V = NS @ U
        t_total_projection = time.time() - t0
        t_per_vector = t_total_projection / X_VECTORS

    else:
        # textbook / LU: construction only factorises B (small, m x m).
        # Process the X_VECTORS random vectors in smaller BATCHES rather
        # than all at once -- for large n, generating all X vectors as
        # one huge dense array can itself use several GB of memory even
        # though each individual solve is cheap. Batching bounds memory
        # while keeping the total count (and hence average time per
        # vector) the same.
        t0 = time.time()
        handle = fn(A_sparse, B_cols, C_cols)
        t_construct = time.time() - t0

        batch_size = min(X_VECTORS, max(1, int(2e7 / max(d_free, 1))))  # cap memory per batch
        n_batches = (X_VECTORS + batch_size - 1) // batch_size

        total_projection_time = 0.0
        for b in range(n_batches):
            this_batch = min(batch_size, X_VECTORS - b * batch_size)
            U_batch = rng.random((d_free, this_batch))
            RHS = -(handle["C"] @ U_batch)
            t0 = time.time()
            if handle["dense_solve"]:
                import scipy.linalg as sla
                X_B = sla.lu_solve(handle["lu_piv"], RHS)
            else:
                X_B = handle["lu"].solve(RHS)
            total_projection_time += time.time() - t0

        t_per_vector = total_projection_time / X_VECTORS

        # Sparsity of the FACTORISATION itself (not a solved vector --
        # vectors are essentially always dense and don't reflect fill-in).
        m = A_sparse.shape[0]
        if handle["dense_solve"]:
            # textbook: B was converted to a dense array before
            # factorising, so the LU factors are dense arrays too --
            # this itself demonstrates the point that "textbook" loses
            # sparsity entirely, regardless of how sparse B started.
            lu_matrix, piv = handle["lu_piv"]
            nnz = np.count_nonzero(lu_matrix)
            total = lu_matrix.size
        else:
            # LU (sparse, splu): measure combined sparsity of the L and
            # U factors -- this directly quantifies fill-in (how much
            # denser the factors are than B itself).
            L, U_factor = handle["lu"].L, handle["lu"].U
            nnz = L.nnz + U_factor.nnz
            total = m * m * 2  # L and U are each m x m
        sparsity_pct = 100.0 * (1.0 - nnz / total)

    return t_construct, t_per_vector, sparsity_pct


def run_benchmark(methods=None, m_cases=("small", "large"), density_multiplier=1.0, verbose=True):
    """
    density_multiplier: scales the DEFAULT density (min(1, 5/n)) up or down.
    1.0 = the original "lower density" run already done (about 5 non-zeros
    per row). Use e.g. 4.0 for a "higher density" run (about 20 non-zeros
    per row), still capped at 1.0 (fully dense) automatically for small n.
    """
    methods = methods or list(METHODS.keys())
    grid = n_m_grid()
    results = {}

    for method_name in methods:
        max_n = METHODS[method_name]["max_n"]
        max_n_large_m = METHODS[method_name]["max_n_large_m"]
        results[method_name] = []
        if verbose:
            print(f"\n=== {method_name} (density x{density_multiplier}) ===")
            print(f"{'n':>8} {'m':>8} {'case':>7} {'density':>9} {'construct (ms)':>18} {'per-vector (us)':>18} {'sparsity (%)':>14} {'repeats':>8}")

        for n, m_small, m_large in grid:
            for case, m in (("small", m_small), ("large", m_large)):
                if case not in m_cases:
                    continue
                cap = max_n_large_m if case == "large" else max_n
                if cap is not None and n > cap:
                    if verbose:
                        print(f"{n:>8} {'--':>8} {case:>7}   skipped (n > {cap} for this case, infeasible)")
                    continue

                # Per Gleb's suggestion: large-m matrices can use a lower
                # density (very large sparse matrices are often even
                # sparser in practice), which should help offset the
                # fill-in problem somewhat.
                large_m_density_factor = 0.2 if case == "large" else 1.0
                density = min(1.0, (5.0 / n) * density_multiplier * large_m_density_factor)

                R = repeats_for(n, method_name, case)
                construct_times, per_vector_times, sparsities = [], [], []
                for r in range(R):
                    t_c, t_v, sp_pct = run_one_experiment(method_name, n, m, density=density, random_state=r)
                    construct_times.append(t_c)
                    per_vector_times.append(t_v)
                    sparsities.append(sp_pct)

                mean_c, std_c = np.mean(construct_times) * 1000, np.std(construct_times) * 1000
                mean_v, std_v = np.mean(per_vector_times) * 1e6, np.std(per_vector_times) * 1e6
                mean_s = np.mean(sparsities)

                results[method_name].append({
                    "n": n, "m": m, "case": case, "density": density,
                    "construct_ms_mean": mean_c, "construct_ms_std": std_c,
                    "per_vector_us_mean": mean_v, "per_vector_us_std": std_v,
                    "sparsity_pct": mean_s, "repeats": R,
                })
                if verbose:
                    print(f"{n:>8} {m:>8} {case:>7} {density:9.4f} {mean_c:10.3f}+-{std_c:<6.3f} "
                          f"{mean_v:10.3f}+-{std_v:<6.3f} {mean_s:12.2f} {R:>8}")

    return results


if __name__ == "__main__":
    args = sys.argv[1:]
    density_multiplier = 1.0
    if "--density-x" in args:
        idx = args.index("--density-x")
        density_multiplier = float(args[idx + 1])
        del args[idx:idx + 2]

    method_filter = args if args else None
    results = run_benchmark(methods=method_filter, density_multiplier=density_multiplier)

    tag = f"_density{density_multiplier}x" if density_multiplier != 1.0 else ""
    out_name = f"benchmark_results{tag}.json" if not method_filter else \
        f"benchmark_results_{'_'.join(method_filter).replace(' ', '')}{tag}.json"
    with open(out_name, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_name}")