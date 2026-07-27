"""Command-line runner for the gated HTE exact-counterfactual layer."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from opal.hte_exact import audit as A
from opal.hte_exact import adapter as D
from opal.hte_exact import common as C
from opal.hte_exact import engine as E
from opal.hte_exact import fixture as F
from opal.hte_exact import validate as V

SMOKE_ROOT = C.ROOT / "reports" / "opal_hte_exact_smoke_v1"
SMOKE_CONFIG = C.ROOT / "config" / "opal_hte_exact_smoke_v1.json"


def smoke() -> dict:
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    canonical = SMOKE_ROOT / "canonical"
    analysis = SMOKE_ROOT / "analysis"
    fixture = F.generate(canonical)
    generated = E.run(SMOKE_CONFIG, canonical, analysis)
    validated = V.validate(SMOKE_CONFIG, canonical, analysis)
    return {
        "mode": "smoke-only", "evidence_role": C.NON_EVIDENTIARY_ROLE,
        "formal_evidence_eligible": False, "fixture": fixture,
        "generated": generated, "validator_status": validated["status"],
        "validator_failed": validated["failed"],
        "output_dir": str(SMOKE_ROOT.relative_to(C.ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--canonicalize", action="store_true")
    parser.add_argument("--freeze-action-bundles", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--freeze-design", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--readiness", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--canonical-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--freeze")
    parser.add_argument("--raw-csv")
    parser.add_argument("--mapping")
    args = parser.parse_args()
    try:
        if args.baseline:
            result = {"mode": "baseline", **E.write_protected_baseline()}
        elif args.smoke_only:
            result = smoke()
        elif args.readiness:
            readiness = C.read_json(E.READINESS) if E.READINESS.is_file() else {}
            code_hash, n_files = E.implementation_tree_hash()
            hash_current = (
                readiness.get("implementation_tree_sha256") == code_hash
                and readiness.get("implementation_files_bound") == n_files
            )
            result = {
                "status": readiness.get(
                    "status", "HTE_IMPLEMENTATION_READINESS_MISSING"
                ),
                "formal_evaluation_permitted": bool(
                    readiness.get("formal_evaluation_permitted", False)
                ),
                "reason": readiness.get("reason"),
                "protected_history_unchanged": E.protected_unchanged(),
                "implementation_readiness_hash_current": hash_current,
                "current_implementation_tree_sha256": code_hash,
                "public_source_audit": readiness.get("public_source_audit"),
                "next_authorized_step": readiness.get("next_authorized_step"),
            }
        elif args.freeze_action_bundles:
            if not args.raw_csv or not args.mapping or not args.freeze:
                parser.error(
                    "--freeze-action-bundles requires --raw-csv, --mapping "
                    "<frozen-design-spec> and --freeze <output-mapping>"
                )
            result = D.freeze_development_action_bundles(
                args.raw_csv, args.mapping, args.freeze
            )
        elif args.canonicalize:
            if not args.raw_csv or not args.mapping or not args.canonical_dir:
                parser.error(
                    "--canonicalize requires --raw-csv, --mapping and --canonical-dir"
                )
            result = D.canonicalize(
                args.raw_csv, args.mapping, args.canonical_dir
            )
        else:
            required = {
                "--config": args.config, "--canonical-dir": args.canonical_dir
            }
            missing = [key for key, value in required.items() if not value]
            if missing:
                parser.error("missing " + ", ".join(missing))
            if args.audit_only:
                report_dir = Path(args.output_dir) if args.output_dir else None
                result = A.audit(args.config, args.canonical_dir, report_dir)
            elif args.freeze_design:
                if not args.freeze:
                    parser.error("--freeze-design requires --freeze <path>")
                result = E.create_design_freeze(
                    args.config, args.canonical_dir, args.freeze
                )
            elif args.evaluate:
                if not args.output_dir:
                    parser.error("--evaluate requires --output-dir")
                result = E.run(
                    args.config, args.canonical_dir, args.output_dir, args.freeze
                )
                validation = V.validate(
                    args.config, args.canonical_dir, args.output_dir
                )
                result["validator_status"] = validation["status"]
                result["validator_failed"] = validation["failed"]
            elif args.validate_only:
                if not args.output_dir:
                    parser.error("--validate-only requires --output-dir")
                result = V.validate(
                    args.config, args.canonical_dir, args.output_dir
                )
            else:
                parser.error("no mode")
        print(json.dumps(result, indent=2, default=str))
        failed = (
            result.get("status") in {
                "HTE_COMPATIBILITY_AUDIT_FAIL", "HTE_EXACT_VALIDATION_FAIL"
            }
            or result.get("validator_status") == "HTE_EXACT_VALIDATION_FAIL"
        )
        return 1 if failed else 0
    except C.HTEContractError as exc:
        print(json.dumps({
            "status": "HTE_FAIL_CLOSED", "error": str(exc),
            "formal_evidence_eligible": False,
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
