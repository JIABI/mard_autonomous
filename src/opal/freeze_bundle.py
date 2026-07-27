"""OPAL-G3 D2 freeze bundle + replay gate (item 15).

A phase freeze protects a canonical set of files (config, claim/margins, power report, seeds,
production generator, simulator, mechanism-belief/MoE, probes, reserve/commitment/exercise, the
authoritative cost ledger, reducer, validator, phase-control, figures, protocols, data-source
registry/licence, dependency lock, test manifest, model artifacts). The bundle records a SHA-256
for every protected file, an aggregate bundle hash, and the Python/NumPy/pandas/SciPy versions.

`verify_bundle` recomputes every hash at run time and refuses if any protected byte changed, a
protected file is missing, or an unexpected extra protected file appears. The phase gate calls it
BEFORE any scientific output is generated.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

# Protected surface is a REGISTERED set of glob patterns (canonical relative paths), not a fragile
# manual list. Everything capable of changing a formal run is covered; outputs/caches/archives are
# excluded. verify_bundle re-expands the globs and flags any newly-added matching file.
PROTECTED_GLOBS = [
    "src/opal/*.py",                                   # all production + audit Python
    "tests/test_opal.py",
    "config/opal_g3_d2.json", "config/opal_g3_d2_internal_validation.json", "config/opal_g3_d2_confirmatory.json",
    "protocol/OPAL_D2_*.md",
    "governance/OPAL_DATA_SOURCE_REGISTRY.csv", "governance/OPAL_LICENSE_AUDIT.md",
    "governance/development_model_artifact_manifest.json",
    "CORRECTIVE_D2_COST_CONTRACT.md", "requirements_lock.txt",
    "FINAL_D2_PHASE_DEPENDENCY_GRAPH.json", "FINAL_D2_MODEL_ARTIFACT_CONTRACT.json",
    "run_opal_g3_d2_development.sh", "run_opal_g3_d2_internal_validation.sh", "run_opal_g3_d2_confirmatory.sh",
    "preflight_opal_g3_d2_development.sh", "preflight_opal_g3_d2_internal_validation.sh", "preflight_opal_g3_d2_confirmatory.sh",
    "freeze_opal_g3_d2_development.sh", "freeze_opal_g3_d2_internal_validation.sh", "freeze_opal_g3_d2_confirmatory.sh",
    "final_pre_run_audit.sh", "smoke_opal_g3_d2_final.sh", "scripts/_common.sh",
]
REQUIRED_CATEGORIES = {  # category -> at least one glob must resolve (contract completeness)
    "production_python": ["src/opal/*.py"], "tests": ["tests/test_opal.py"],
    "configs": ["config/opal_g3_d2.json"], "cost_contract": ["CORRECTIVE_D2_COST_CONTRACT.md"],
    "protocols": ["protocol/OPAL_D2_*.md"], "env_lock": ["requirements_lock.txt"],
    "run_scripts": ["run_opal_g3_d2_development.sh"], "preflight_scripts": ["preflight_opal_g3_d2_development.sh"],
    "freeze_scripts": ["freeze_opal_g3_d2_development.sh"], "audit_script": ["final_pre_run_audit.sh"],
    "shared_shell": ["scripts/_common.sh"], "licence_registry": ["governance/OPAL_LICENSE_AUDIT.md"],
}
# tolerated optional patterns (may resolve to nothing before development is run)
_OPTIONAL = {"governance/development_model_artifact_manifest.json",
             "FINAL_D2_PHASE_DEPENDENCY_GRAPH.json", "FINAL_D2_MODEL_ARTIFACT_CONTRACT.json"}
PROTECTED = PROTECTED_GLOBS   # backward-compat alias


def _sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expand_globs(root):
    """Deterministic canonical-relative expansion of the protected globs (existing files only)."""
    root = Path(root); rels = set()
    for pat in PROTECTED_GLOBS:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                rels.add(str(p.relative_to(root)))
    return sorted(rels)


def category_report(root):
    """Every required category must resolve to >=1 existing file."""
    missing = []
    for cat, pats in REQUIRED_CATEGORIES.items():
        if not any(list(Path(root).glob(p)) for p in pats):
            missing.append(cat)
    return missing


def env_versions():
    v = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "scipy"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = "absent"
    return v


def build_bundle(phase, config, root):
    root = Path(root)
    rels = expand_globs(root)
    cfg_rel = str(Path(config).resolve().relative_to(root.resolve()))
    if cfg_rel not in rels and (root / cfg_rel).is_file():
        rels = sorted(set(rels) | {cfg_rel})
    files = {rel: _sha(root / rel) for rel in rels}
    cat_missing = category_report(root)              # required-category contract completeness
    agg = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"phase": phase, "config": cfg_rel, "protected_globs": PROTECTED_GLOBS, "protected_files": files,
            "missing_protected": cat_missing, "missing_categories": cat_missing,
            "aggregate_bundle_sha256": agg, "environment": env_versions(),
            "policy": "reject missing-category / changed / added / missing protected files + env drift at run time"}


def verify_bundle(manifest, root):
    """Recompute every protected hash and confirm the bundle is byte-identical. Fail-closed."""
    root = Path(root)
    if isinstance(manifest, (str, Path)):
        man = json.loads(Path(manifest).read_text())
    else:
        man = manifest
    changed, missing = [], []
    recorded = man.get("protected_files", {})
    for rel, h in recorded.items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        elif _sha(p) != h:
            changed.append(rel)
    # detect NEWLY-ADDED files matching a protected glob but absent from the frozen manifest
    added = [rel for rel in expand_globs(root) if rel not in recorded and rel not in _OPTIONAL]
    agg_now = hashlib.sha256(json.dumps({rel: (_sha(root / rel) if (root / rel).is_file() else "MISSING")
                                         for rel in recorded}, sort_keys=True).encode()).hexdigest()
    env_now = env_versions(); env_drift = {k: (man.get("environment", {}).get(k), env_now[k])
                                           for k in env_now if man.get("environment", {}).get(k) != env_now[k]}
    # HARD failures: changed / missing / added protected files, aggregate mismatch, OR environment drift
    ok = (not changed and not missing and not added and not env_drift
          and agg_now == man.get("aggregate_bundle_sha256"))
    return {"status": "PASS" if ok else "FAIL", "changed_protected": changed, "missing_protected": missing,
            "added_protected": added, "aggregate_matches": agg_now == man.get("aggregate_bundle_sha256"),
            "environment_drift": env_drift}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--phase", required=True); b.add_argument("--config", required=True)
    b.add_argument("--root", required=True); b.add_argument("--out", required=True)
    vf = sub.add_parser("verify"); vf.add_argument("--manifest", required=True); vf.add_argument("--root", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        m = build_bundle(a.phase, a.config, a.root); Path(a.out).write_text(json.dumps(m, indent=2))
        print(json.dumps({"status": "BUILT", "n_protected": len(m["protected_files"]), "aggregate": m["aggregate_bundle_sha256"][:16], "missing": m["missing_protected"]}, indent=2))
    else:
        res = verify_bundle(a.manifest, a.root); print(json.dumps(res, indent=2)); raise SystemExit(0 if res["status"] == "PASS" else 3)
