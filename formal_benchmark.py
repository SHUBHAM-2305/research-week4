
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
    
    import scipy.linalg as sla
    m, n = A_sparse.shape
    B = A_sparse[:, B_cols].toarray()
    C = A_sparse[:, C_cols]  # keep sparse -- only ever need C @ u
    lu_piv = sla.lu_factor(B)
    return {"lu_piv": lu_piv, "C": C, "B_cols": B_cols, "C_cols": C_cols, "n": n, "dense_solve": True}


def construct_lu(A_sparse, B_cols, C_cols):
   
    m, n = A_sparse.shape
    A_csc = A_sparse.tocsc()
    B = A_csc[:, B_cols].tocsc()   # CSC required by splu
    C = A_csc[:, C_cols]           # keep sparse
    lu = spla.splu(B)              # ONE sparse factorisation
    return {"lu": lu, "C": C, "B_cols": B_cols, "C_cols": C_cols, "n": n, "dense_solve": False}


def construct_qr_pyspqr(A_sparse, B_cols=None, C_cols=None):
   
    from pyspqr import qr as pyspqr_qr
    m, n = A_sparse.shape
    A_csc = sp.csc_matrix(A_sparse.T)  # QR of A^T, as in the dense QR method
    q, r, perm = pyspqr_qr(A_csc)
    return {"q": q, "r": r, "m": m, "n": n, "pyspqr": True}


def apply_pyspqr(handle, u):
   
    m, n = handle["m"], handle["n"]
    padded = np.zeros(n)
    padded[m:] = u
    return handle["q"] @ padded


def apply_factored(handle, u):
    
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

        
        R = handle["r"]
        sparsity_pct = 100.0 * (1.0 - R.nnz / (R.shape[0] * R.shape[1]))

    elif needs_dense:
       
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

        
        m = A_sparse.shape[0]
        if handle["dense_solve"]:
            
            lu_matrix, piv = handle["lu_piv"]
            nnz = np.count_nonzero(lu_matrix)
            total = lu_matrix.size
        else:
           
            L, U_factor = handle["lu"].L, handle["lu"].U
            nnz = L.nnz + U_factor.nnz
            total = m * m * 2  # L and U are each m x m
        sparsity_pct = 100.0 * (1.0 - nnz / total)

    return t_construct, t_per_vector, sparsity_pct


def run_benchmark(methods=None, m_cases=("small", "large"), density_multiplier=1.0, verbose=True):
   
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
