"""Cap BLAS / OpenMP threads; import before numpy or torch in every entry point.

The node has 64 cores but our slice allows 4 CPUs (CPUQuota=400%). OpenBLAS and torch
default to one thread per core, which made a 1087 x 1087 correlation estimate 150x slower
(37 s instead of 0.24 s). VOL_THREADS overrides the default of 4.

Set threads only through these variables, before import. Calling torch.set_num_threads
after numpy and torch are loaded breaks torch's batched LU solves in this environment
(torch's LAPACK is MKL, numpy's BLAS is OpenBLAS): torch.linalg.solve then fails with
"Pivots given to lu_solve must all be greater or equal to 1".
"""

import os

N_THREADS = os.environ.get("VOL_THREADS", "4")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, N_THREADS)
