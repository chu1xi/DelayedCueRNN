"""Reproducible synthetic experiments on context-dependent evidence integration."""

import os

# Tiny matrix products run faster and more predictably with one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
