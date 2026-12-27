"""Optional oneMKL path for the scipy sparse products of fluence-based quantities.

When ``sparse-dot-mkl`` (extra ``sparse-mkl``) is installed and a oneMKL runtime
(``libmkl_rt``) can be loaded, the products ``A @ w`` and ``g @ A`` of scipy sparse
influence matrices on numpy arrays are computed with oneMKL. In every other case, and
on any failure, the callers keep the stock scipy / array-API product, so results and
behaviour are unchanged for users who do not install the extra.

The path can be switched off with ``PYRADPLAN_USE_SPARSE_MKL=false`` (environment
variable or ``.env`` file) or at runtime with
``pyRadPlan.settings.sparse_mkl.enabled = False``.

Inside :mod:`scipy.optimize` (the scipy solver) the products run single-threaded in
MKL, because MKL's worker threads otherwise slow that solver down. Products of small
matrices (fewer than :data:`SMALL_MATRIX_NNZ` stored entries) also run single-threaded,
because MKL's default thread count made them slower than the default sparse products
with other solvers too. Larger matrices elsewhere use MKL's default thread count. A
thread count set by the user through ``MKL_NUM_THREADS`` or ``OMP_NUM_THREADS`` is
always kept.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import logging
import os
import sys
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

#: ``sparse_dot_mkl`` module once loaded, ``False`` if loading failed, ``None`` if not tried.
_sdm: Any = None
#: Set after a oneMKL product raised, so later products go straight to the stock path.
_runtime_failed = False

_FLOAT_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_SCIPY_SPARSE = (sp.csr_matrix, sp.csr_array, sp.csc_matrix, sp.csc_array)


def _settings_allow() -> bool:
    from pyRadPlan._settings import settings  # noqa: PLC0415 - avoid import cycles

    return bool(settings.sparse_mkl.enabled)


def _loaded_library_paths() -> list[str]:
    """Return the shared libraries mapped into this process (best effort)."""
    try:
        from pyRadPlan.util.openmp import _loaded_modules  # noqa: PLC0415

        return list(_loaded_modules())
    except Exception:  # pragma: no cover - defensive  # noqa: BLE001
        return []


def _is_mkl_rt(path: str) -> bool:
    name = os.path.basename(path).lower()
    if name.startswith("libmkl_rt"):
        return ".so" in name or name.endswith(".dylib")
    return name.startswith("mkl_rt") and ".dll" in name


def loaded_mkl_runtimes() -> list[str]:
    """Return the distinct ``libmkl_rt`` files currently mapped into this process."""
    return sorted({os.path.realpath(p) for p in _loaded_library_paths() if _is_mkl_rt(p)})


def _candidate_mkl_paths() -> list[str]:
    """Locations of ``libmkl_rt`` that the dynamic loader may not search by itself.

    The pip ``mkl`` wheel puts ``libmkl_rt`` into ``<prefix>/lib`` (``Library/bin`` on
    Windows), which is not on the loader path of a plain virtual environment. conda
    uses the same directory but adds it to the loader path.
    """
    if sys.platform == "win32":
        names = ["mkl_rt.dll"] + [f"mkl_rt.{i}.dll" for i in range(3, 0, -1)]
        subdirs = [os.path.join("Library", "bin"), "bin"]
    elif sys.platform == "darwin":
        names = ["libmkl_rt.dylib"]
        subdirs = ["lib"]
    else:
        names = ["libmkl_rt.so"] + [f"libmkl_rt.so.{i}" for i in range(3, 0, -1)]
        subdirs = ["lib"]

    prefixes = [sys.prefix]
    conda = os.environ.get("CONDA_PREFIX")
    if conda and conda not in prefixes:
        prefixes.append(conda)

    paths = []
    explicit = os.environ.get("MKL_RT")
    if explicit:
        paths.append(explicit)
    for prefix in prefixes:
        for sub in subdirs:
            for name in names:
                paths.append(os.path.join(prefix, sub, name))
    return paths


def _preload_mkl_runtime() -> None:
    """Make a mapped or locally installed ``libmkl_rt`` visible to the loader.

    Loading it with ``RTLD_GLOBAL`` lets ``sparse-dot-mkl`` find it by name afterwards.
    An already mapped runtime is reused first, so a second MKL build is not mapped next
    to it. If no candidate exists nothing happens and the import decides.
    """
    if sys.platform == "win32":
        mode = 0
        loader: Any = ctypes.WinDLL
    else:
        mode = getattr(ctypes, "RTLD_GLOBAL", 0)
        loader = ctypes.CDLL

    mapped = loaded_mkl_runtimes()
    for path in mapped + [p for p in _candidate_mkl_paths() if os.path.isfile(p)]:
        try:
            loader(path, mode=mode)
            return
        except OSError:
            logger.debug("Could not preload MKL runtime %s", path, exc_info=True)


def _openmp_clash() -> Optional[str]:
    """Return why loading oneMKL could abort the process, or ``None``.

    oneMKL uses Intel's OpenMP runtime. If another copy of it (or LLVM's) is already
    loaded from a different file, e.g. the one PyTorch ships on Linux, initializing the
    second copy can abort the interpreter (see :mod:`pyRadPlan.util.openmp`).
    """
    try:
        from pyRadPlan.util import openmp  # noqa: PLC0415
    except ImportError:  # pragma: no cover - defensive
        return None
    if openmp.duplicate_runtimes_allowed() or loaded_mkl_runtimes():
        return None
    loaded = openmp.loaded_runtimes()
    if not loaded:
        return None
    clash = openmp.blocked_by_openmp("mkl")
    if clash:
        return clash
    return f"an OpenMP runtime ({', '.join(sorted(loaded))}) is already loaded"


def _load() -> Any:
    """Load ``sparse_dot_mkl`` once; return the module or ``None``."""
    global _sdm  # noqa: PLW0603
    if _sdm is not None:
        return _sdm or None

    clash = _openmp_clash()
    if clash is not None:
        _sdm = False
        logger.info("oneMKL sparse path not used: %s", clash)
        return None

    _preload_mkl_runtime()
    try:
        module = importlib.import_module("sparse_dot_mkl")
    except Exception as exc:  # noqa: BLE001 - ImportError, OSError, or a broken install
        _sdm = False
        if importlib.util.find_spec("sparse_dot_mkl") is not None:
            logger.warning(
                "sparse-dot-mkl is installed but oneMKL could not be loaded (%s); "
                "using the default sparse products.",
                exc,
            )
        else:
            logger.debug("sparse-dot-mkl not installed; using the default sparse products.")
        return None

    _sdm = module
    runtimes = loaded_mkl_runtimes()
    try:
        version = module.get_version_string().strip()
    except Exception:  # pragma: no cover - defensive  # noqa: BLE001
        version = "unknown version"
    logger.info("oneMKL sparse path active: %s (%s)", version, ", ".join(runtimes) or "?")
    if len(runtimes) > 1:
        logger.warning(
            "More than one MKL runtime is loaded (%s). Mixing MKL builds is not "
            "supported; set MKL_RT to the one to use, or PYRADPLAN_USE_SPARSE_MKL=false "
            "to keep the default sparse products.",
            ", ".join(runtimes),
        )
    return module


def sparse_mkl_available() -> bool:
    """Return whether the oneMKL sparse path is enabled and usable in this process."""
    if _runtime_failed or not _settings_allow():
        return False
    return _load() is not None


#: Environment variables through which the user chooses the MKL thread count.
_THREAD_ENV_VARS = ("MKL_NUM_THREADS", "OMP_NUM_THREADS")

#: Matrices with fewer stored entries than this run single-threaded in MKL (unless the
#: user set the thread count). Chosen between the TG119 photon Dij at 7.5 mm (about
#: 6.0 million nonzeros), where default-threaded MKL was slower than scipy, and at
#: 5 mm (about 19.8 million nonzeros), where it was faster with ipax.
SMALL_MATRIX_NNZ = 10_000_000


def _user_set_threads() -> bool:
    """Return whether the user set the MKL/OpenMP thread count explicitly."""
    return any(os.environ.get(name, "").strip() for name in _THREAD_ENV_VARS)


def _called_from_scipy_optimize() -> bool:
    """Return whether the current call originates in :mod:`scipy.optimize`.

    The scipy solver (L-BFGS-B) runs multi-threaded BLAS work of its own between the
    sparse products. MKL's worker threads competing with it made that solver slower
    than the default sparse products, while ipax, which is single-threaded between
    products, benefits from MKL's default thread count.
    """
    frame = sys._getframe(1)
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name == "scipy.optimize" or name.startswith("scipy.optimize."):
            return True
        frame = frame.f_back
    return False


def _small(a: Any, b: Any) -> bool:
    """Return whether the sparse operand has fewer than :data:`SMALL_MATRIX_NNZ` entries."""
    matrix = a if sp.issparse(a) else b
    return int(matrix.nnz) < SMALL_MATRIX_NNZ


def _dot(module: Any, a: Any, b: Any) -> Any:
    """``module.dot_product_mkl(a, b)``, single-threaded for small matrices and in scipy.optimize."""
    if _user_set_threads() or not (_small(a, b) or _called_from_scipy_optimize()):
        return module.dot_product_mkl(a, b)
    previous = module.mkl_set_num_threads_local(1)
    try:
        return module.dot_product_mkl(a, b)
    finally:
        module.mkl_set_num_threads_local(previous)


def _module_for(matrix: Any, vector: Any) -> Any:
    """Return the ``sparse_dot_mkl`` module if this product may use oneMKL, else ``None``."""
    if not isinstance(matrix, _SCIPY_SPARSE) or matrix.dtype not in _FLOAT_DTYPES:
        return None
    # Only plain numpy arrays: subclasses and other array-API namespaces keep their path.
    if type(vector) is not np.ndarray or vector.dtype != matrix.dtype:
        return None
    if vector.ndim not in (1, 2):
        return None
    if not sparse_mkl_available():
        return None
    return _sdm


def _disable_after_failure(exc: BaseException) -> None:
    global _runtime_failed  # noqa: PLW0603
    _runtime_failed = True
    logger.warning(
        "oneMKL sparse product failed (%s: %s); using the default sparse products.",
        type(exc).__name__,
        exc,
    )


def sparse_matvec(matrix: Any, vector: Any) -> Any:
    """Return ``matrix @ vector``, through oneMKL when that path is usable."""
    module = _module_for(matrix, vector)
    if module is None:
        return matrix @ vector
    try:
        return _dot(module, matrix, vector)
    except Exception as exc:  # noqa: BLE001 - any failure falls back to the stock product
        _disable_after_failure(exc)
        return matrix @ vector


def sparse_vecmat(vector: Any, matrix: Any) -> Any:
    """Return ``vector @ matrix``, through oneMKL when that path is usable."""
    result = try_sparse_vecmat(vector, matrix)
    if result is None:
        # Called on the matrix so scipy accepts array_api_strict operands
        return matrix.__rmatmul__(vector)
    return result


def try_sparse_vecmat(vector: Any, matrix: Any) -> Optional[Any]:
    """Return ``vector @ matrix`` from oneMKL, or ``None`` if the stock path should run.

    For callers whose stock expression is not ``matrix.__rmatmul__(vector)``, e.g. the
    transpose form ``(matrix.T @ vector.T).T``.
    """
    module = _module_for(matrix, vector)
    if module is None:
        return None
    try:
        return _dot(module, vector, matrix)
    except Exception as exc:  # noqa: BLE001 - any failure falls back to the stock product
        _disable_after_failure(exc)
        return None


def _reset_state() -> None:
    """Forget cached load results (for tests)."""
    global _sdm, _runtime_failed  # noqa: PLW0603
    _sdm = None
    _runtime_failed = False
