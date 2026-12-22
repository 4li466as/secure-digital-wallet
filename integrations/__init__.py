"""Adapter layer for the open-source analysis tools.

Each sub-package wraps one external tool.  The adapters never modify the
existing MPI (``wallet/mpi_program.py``, ``wallet/search.py``,
``wallet/scan_core.py``) or CUDA (``wallet/detect.py``) implementations.
"""
