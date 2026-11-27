"""Locate, verify and import the NC-CSF engine (github.com/kyoungeui03/nccsf).

The engine is a separate repository cloned to ``external/nccsf``. It is put on ``sys.path``
only when first needed, checked once per process by ``nccsf_guard.verify_nccsf`` (a stale
engine does not crash, it returns wrong survival-probability numbers), and the imported
``censored`` package is checked to come from that checkout rather than from any other
directory on ``sys.path``.
"""
from __future__ import annotations

import sys
from pathlib import Path

def _resolve_nccsf_root() -> Path:
    """Locate ``external/nccsf`` at the repository root (one level above this file)."""
    here = Path(__file__).resolve()
    repo_root = here.parents[1]
    nccsf_root = repo_root / "external" / "nccsf"
    if not (nccsf_root / "censored" / "final_censored_model_conditional.py").exists():
        raise RuntimeError(
            f"DUET cannot find the NC-CSF reference at {nccsf_root}. "
            "Run `git clone https://github.com/kyoungeui03/nccsf.git external/nccsf` "
            "from the repository root."
        )
    return nccsf_root


_ENGINE_VERIFIED = False


def _verify_nccsf_once(nccsf_root: Path) -> None:
    """Abort if the engine checkout is stale (see pipeline/nccsf_guard.py).

    ``external/nccsf`` is a SEPARATE, gitignored repo, so a current DUET can sit on
    top of a stale engine -- which does not crash, it silently returns wrong
    survival-probability numbers. Checked once per process. Fail-closed on the
    fixes, fail-open if the guard module itself is unavailable.
    """
    global _ENGINE_VERIFIED
    if _ENGINE_VERIFIED:
        return
    scripts_dir = str(Path(__file__).resolve().parent)
    try:
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from nccsf_guard import verify_nccsf  # type: ignore
    except Exception:  # noqa: BLE001 -- guard absent must not block a correct engine
        _ENGINE_VERIFIED = True
        return
    verify_nccsf(nccsf_root)     # raises RuntimeError with instructions if stale
    _ENGINE_VERIFIED = True


def _ensure_nccsf_importable() -> None:
    """Idempotently prepend the vendored NC-CSF directory to ``sys.path``."""
    nccsf_root = _resolve_nccsf_root()
    _verify_nccsf_once(nccsf_root)
    nccsf_str = str(nccsf_root)
    if nccsf_str not in sys.path:
        sys.path.insert(0, nccsf_str)


def _assert_engine_not_shadowed(module, nccsf_root: Path) -> None:
    """Refuse a `censored` package that resolved somewhere other than external/nccsf.

    `censored` is a bare top-level package name, so ANY directory on sys.path holding a
    `censored/` folder can answer the import. A stale copy left at duet/pipeline/censored/
    did exactly that at VUMC. The parent process had already put external/nccsf first and
    fitted the point estimate against the real engine, while the loky workers resolved the
    copy -- so the point estimate came out bit-identical to a healthy run and every
    bootstrap replicate was computed by different code. That is invisible in the output:
    same cohort, same manifest, same point, replicates quietly wrong.

    Checked per process rather than once, because the parent and the workers are exactly
    what can disagree, and every worker calls this before it fits anything.
    """
    got = getattr(module, "__file__", None)
    if not got:
        return
    got_p = Path(got).resolve()
    root = nccsf_root.resolve()
    try:
        got_p.relative_to(root)
    except ValueError:
        raise RuntimeError(
            "NC-CSF ENGINE SHADOWED -- refusing to run.\n\n"
            f"  `censored` resolved to : {got_p}\n"
            f"  expected under         : {root}\n\n"
            "Some other directory on sys.path holds a `censored/` package and answered the\n"
            "import first. Delete or rename it. A stale copy here does NOT announce itself:\n"
            "the point estimate can come out identical while the bootstrap replicates are\n"
            "computed by the wrong code.\n\n"
            f"  sys.path[:5] = {sys.path[:5]}"
        ) from None


def _import_conditional_nccsf():
    """Import ``ConditionalCensoringFinalCensoredModel`` after path setup."""
    _ensure_nccsf_importable()
    # Imported here (not at module top) so the heavy deps load only on demand.
    from censored import final_censored_model_conditional as _mod  # type: ignore

    _assert_engine_not_shadowed(_mod, _resolve_nccsf_root())
    return _mod.ConditionalCensoringFinalCensoredModel
