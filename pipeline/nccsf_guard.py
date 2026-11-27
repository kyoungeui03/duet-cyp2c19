"""Verify the NC-CSF engine under ``external/nccsf/`` carries the required fixes.

WHY THIS EXISTS
---------------
``external/nccsf/`` is a SEPARATE repository (github.com/kyoungeui03/nccsf), and
DUET's .gitignore excludes it. So ``git pull`` inside DUET does NOT update the
engine -- it is entirely possible to run a current DUET against a stale engine.

That combination is dangerous rather than merely inconvenient. The engine fix
``event_delta`` separates two labels for the same subject at the horizon:

    nuisance_delta[t >= h] = 1.0   # left the risk set        (censoring model)
    event_delta[t >= h]    = 0.0   # did NOT have the event   (arm event model)

Without it, every subject who REACHES the horizon event-free is counted as an
EVENT, so the arm-wise S(h) collapses (measured: 0.10 against a true 0.29) and
the treated-minus-control contrast becomes an out-of-range number. The damage
scales with the fraction of the cohort reaching h -- 84.5% for clopidogrel+PPI
at h=365 -- and it gets WORSE, not better, at shorter horizons. The failure is
often silent: only the most extreme track looks obviously broken, while the rest
return plausible-but-wrong numbers.

So we refuse to run rather than emit numbers we cannot stand behind.

USAGE
-----
    python pipeline/nccsf_guard.py          # standalone report (exit 0 = OK)
    verify_nccsf()                         # raises RuntimeError if stale

Stdlib only, so this can never fail for dependency reasons.
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

# Engine commit that introduced the required fixes (informational; the real check
# is capability-based below, so a tarball copy or a later commit still passes).
REQUIRED_NCCSF_COMMIT = "7fae13e"
NCCSF_REMOTE = "https://github.com/kyoungeui03/nccsf.git"
NCCSF_BRANCH = "feat/dual-estimand-survprob"

# (relative path, regex, human description). Capability checks rather than a SHA
# comparison: they stay true across rebases/renames and work without git.
# Patterns match the LOAD-BEARING LINES, not merely the identifier: a bare `event_delta`
# also appears in comments, and a hand-edited engine could keep the name while dropping the
# behaviour. Each pattern below is present at 6d4c4b7 and ABSENT on the pre-fix branches
# (verified against origin/main), so they discriminate rather than just describe. The
# horizon-zeroing assignment and its consumption by the arm event model are the two lines
# that actually implement the fix; the clip patterns tolerate int literals and type
# annotations so an innocuous reformat cannot block a correct engine.
REQUIRED_FIXES: list[tuple[str, str, str]] = [
    ("censored/final_censored_model.py", r"def fit_components\([^)]*sample_weight",
     "fit_components accepts sample_weight (Dirichlet / Bayesian bootstrap)"),
    ("censored/final_censored_model.py", r"censoring_clip_min",
     "IPCW weight cap configurable in the MODEL, not only in censored_baseline.py"),
    ("censored/final_censored_model.py", r"censoring_feature_index",
     "conditional censoring design can be restricted to a column subset"),
    ("censored/censored_baseline.py", r"event_delta\s*\[[^\]]*horizon[^\]]*\]\s*=\s*0",
     "horizon-reachers labelled CENSORED (not events) in the CSF baseline"),
    ("censored/censored_baseline.py", r"target_inputs\[\s*[\"']event_delta[\"']\s*\]",
     "arm event model actually consumes event_delta (CSF baseline)"),
    ("censored/final_censored_model.py", r"event_delta\s*\[[^\]]*horizon[^\]]*\]\s*=\s*0",
     "horizon-reachers labelled CENSORED (not events) in the final model"),
    ("censored/final_censored_model.py", r"target_inputs\[\s*[\"']event_delta[\"']\s*\]",
     "arm event model actually consumes event_delta (final model)"),
    ("censored/censored_baseline.py", r"censoring_clip_min\s*(?::[^=\n]*)?=\s*(?:0\.05|5e-2)",
     "censoring-weight floor raised to 0.05 (heavy-censoring stability)"),
    ("censored/censored_baseline.py", r"clip\(\s*tau\s*,\s*-1(?:\.0)?\s*,\s*1(?:\.0)?\s*,?\s*\)",
     "survival-probability CATE clipped to [-1, 1] (out-of-range leaf guard)"),
    ("censored/final_censored_model.py", r"clip\(\s*tau\s*,\s*-1(?:\.0)?\s*,\s*1(?:\.0)?\s*,?\s*\)",
     "survival-probability CATE clipped to [-1, 1] in the final model"),
]

# A substring check cannot tell a working engine from a half-applied one. The VUMC
# re-run died on `FinalCensoredModel.__init__() got an unexpected keyword argument
# 'censoring_clip_min'` while the collaborator could see the string `censoring_clip_min`
# sitting in the very file that raised -- REQUIRED_FIXES passed, the fit did not.
# These entries parse the file and read the actual parameter lists, so a name only
# matters where the caller will really pass it. AST, not import: the guard must stay
# stdlib-only and must never execute engine code to check it.
#
# The stage-1 forest is listed as well as the model. An earlier engine commit added the
# knobs to the model and the stage-2 nuisance but not to the stage-1 forest, so stage 1
# silently kept the 100x cap while stage 2 used the configured one -- a wrong number, no
# error. That is exactly the shape of bug a substring check cannot see.
REQUIRED_SIGNATURES: list[tuple[str, str, str, tuple[str, ...], str]] = [
    ("censored/final_censored_model.py", "FinalCensoredModel", "__init__",
     ("censoring_clip_min", "censoring_feature_index"),
     "the MODEL accepts the censoring knobs (run_track passes both by name)"),
    ("censored/final_censored_model.py", "FinalCensoredModel", "fit_components",
     ("sample_weight",),
     "fit_components accepts sample_weight (Dirichlet / Bayesian bootstrap)"),
    ("censored/final_censored_model.py", "_FinalCensoredNuisance", "__init__",
     ("censoring_clip_min", "censoring_feature_index"),
     "the stage-2 nuisance accepts the censoring knobs"),
    ("censored/final_censored_model.py", "_SinglePassBridgeFeatureCensoredSurvivalForest",
     "__init__", ("censoring_clip_min", "censoring_feature_index"),
     "the stage-1 forest accepts them too (else stage 1 keeps the default cap)"),
    ("censored/final_censored_model.py", "_FinalCensoredNuisance", "_build_censor_features",
     ("self",),
     "_build_censor_features is an INSTANCE method (a @staticmethod cannot see the "
     "restricted column index, so --censoring-features would be silently ignored)"),
]


def _signature_params(source: str, cls_name: str, func_name: str) -> tuple[str, ...] | None:
    """Parameter names of ``cls_name.func_name``, or None if it is not defined.

    Every kind of parameter counts -- positional-only, positional-or-keyword,
    keyword-only -- because the caller may legitimately pass by position or name.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not (isinstance(node, ast.ClassDef) and node.name == cls_name):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == func_name:
                a = item.args
                return tuple(x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs))
    return None


_SYNC_HINT = (
    "FIX (from the repository root) -- check out the engine commit this code was run with:\n"
    "    git -C external/nccsf fetch origin && git -C external/nccsf checkout b9a8ee3\n"
    "\n"
    "or update the engine branch by hand:\n"
    f"    git -C external/nccsf pull origin {NCCSF_BRANCH}\n"
)


def resolve_nccsf_root(start: Path | None = None) -> Path:
    """Locate ``external/nccsf`` from this file (pipeline/ -> repo root)."""
    here = (start or Path(__file__)).resolve()
    return here.parents[1] / "external" / "nccsf"


def engine_commit(nccsf_root: Path) -> str | None:
    """Short SHA of the ENGINE checkout, or None when it cannot be established.

    ``git -C <dir> rev-parse HEAD`` walks UP the directory tree, so on a tarball copy
    of the engine (no .git) it happily returns DUET's OWN commit -- a real-looking but
    fabricated engine version, printed right above "required: 6d4c4b7 or later". We
    therefore confirm the repository toplevel IS the engine directory before trusting it.
    """
    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(nccsf_root), *args],
                                 capture_output=True, text=True, timeout=10, check=False)
        except Exception:  # noqa: BLE001 -- git absent/offline is informational only
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    top = _git("rev-parse", "--show-toplevel")
    if not top:
        return None
    try:
        if Path(top).resolve() != Path(nccsf_root).resolve():
            return None          # the SHA would belong to an enclosing repo, not the engine
    except Exception:  # noqa: BLE001
        return None
    return _git("rev-parse", "--short", "HEAD")


def check_nccsf(nccsf_root: Path | None = None) -> dict:
    """Capability report for the engine checkout. Never raises."""
    root = nccsf_root or resolve_nccsf_root()
    report: dict = {"root": str(root), "present": root.is_dir(),
                    "commit": None, "checks": [], "missing": [], "ok": False}
    if not report["present"]:
        report["missing"].append(f"{root} does not exist (engine not cloned)")
        return report
    report["commit"] = engine_commit(root)
    for rel, pattern, desc in REQUIRED_FIXES:
        path = root / rel
        try:
            found = bool(re.search(pattern, path.read_text(encoding="utf-8", errors="replace")))
            detail = None if found else "pattern not found"
        except FileNotFoundError:
            found, detail = False, "file missing"
        except Exception as exc:  # noqa: BLE001 -- unreadable == unverifiable == fail
            found, detail = False, f"unreadable ({type(exc).__name__})"
        report["checks"].append({"file": rel, "description": desc, "ok": found, "detail": detail})
        if not found:
            report["missing"].append(f"{rel}: {desc} [{detail}]")

    for rel, cls_name, func_name, params, desc in REQUIRED_SIGNATURES:
        path = root / rel
        try:
            got = _signature_params(path.read_text(encoding="utf-8", errors="replace"),
                                    cls_name, func_name)
        except FileNotFoundError:
            got, detail = None, "file missing"
        except Exception as exc:  # noqa: BLE001 -- unreadable == unverifiable == fail
            got, detail = None, f"unreadable ({type(exc).__name__})"
        else:
            detail = None if got is not None else f"{cls_name}.{func_name} not defined"
        if got is not None:
            absent = [q for q in params if q not in got]
            if absent:
                detail = (f"{cls_name}.{func_name} does not accept "
                          f"{', '.join(absent)} (has: {', '.join(got) or 'no parameters'})")
        ok = got is not None and detail is None
        label = f"{cls_name}.{func_name}({', '.join(params)})"
        report["checks"].append({"file": rel, "description": f"{label} -- {desc}",
                                 "ok": ok, "detail": detail})
        if not ok:
            report["missing"].append(f"{rel}: {label} [{detail}]")

    report["ok"] = not report["missing"]
    return report


def verify_nccsf(nccsf_root: Path | None = None) -> dict:
    """Raise RuntimeError with actionable instructions when the engine is stale."""
    report = check_nccsf(nccsf_root)
    if report["ok"]:
        return report
    lines = [
        "NC-CSF ENGINE IS STALE OR INCOMPLETE -- refusing to run.",
        "",
        f"  engine path   : {report['root']}",
        f"  engine commit : {report['commit'] or '(unknown -- git unavailable)'}",
        f"  required      : {REQUIRED_NCCSF_COMMIT} or later ({NCCSF_BRANCH})",
        "",
        "Missing fixes:",
    ]
    lines += [f"  - {m}" for m in report["missing"]]
    lines += [
        "",
        "Why this is fatal rather than a warning: without the event_delta fix every",
        "subject who reaches the horizon event-free is scored as an EVENT, so S(h)",
        "collapses and the survival-probability contrast is wrong -- usually silently,",
        "on EVERY track, not just the one that looks obviously broken.",
        "",
        _SYNC_HINT,
    ]
    raise RuntimeError("\n".join(lines))


def main() -> int:
    report = check_nccsf()
    print("NC-CSF engine verification")
    print(f"  path   : {report['root']}")
    print(f"  commit : {report['commit'] or '(unknown -- git unavailable)'}")
    if not report["present"]:
        print("\nFAIL: engine directory not found.\n")
        print(f"    git clone -b {NCCSF_BRANCH} {NCCSF_REMOTE} external/nccsf")
        return 1
    print()
    for c in report["checks"]:
        print(f"  [{'OK  ' if c['ok'] else 'FAIL'}] {c['file']}: {c['description']}"
              + (f"  <- {c['detail']}" if c["detail"] else ""))
    if report["ok"]:
        print("\nPASS: engine carries all required fixes.")
        return 0
    print("\nFAIL: engine is stale -- the pipeline will refuse to run.\n")
    print(_SYNC_HINT)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
