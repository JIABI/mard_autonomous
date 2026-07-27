"""OPAL-G3 D2 phase-dependency governance (dev -> IV -> confirmatory).

Reusable checks called by preflight scripts, freeze scripts, phase-control freeze/gate and the
direct generator invocation. No weaker shell-only duplicate is permitted. Every check is
fail-closed and returns explicit blockers.
"""
from __future__ import annotations

import json
from pathlib import Path

# scientific/governance fields must contain LITERAL values, never inherited/pending placeholders
PLACEHOLDER_TOKENS = ("INHERIT_FROM", "UNSET", "PENDING", "PLACEHOLDER", "TO_BE_CONFIRMED", "TBD")
# fields scanned for placeholders (scientific/governance surface, not protocol_status which is a state)
SCANNED_FIELDS = ("d2_inference", "confirmatory_sample_size", "iv_refit_rule", "friction", "capacity",
                  "d2_development_design", "parent_development_manifest_sha256", "parent_model_manifest_sha256")


def scan_placeholders(cfg):
    """Return [(path, value)] for any scanned scientific/governance field whose (stringified) value
    contains a forbidden inheritance/pending token."""
    hits = []

    def walk(prefix, node):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}.{k}", v)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(f"{prefix}[{i}]", v)
        else:
            s = str(node)
            if any(tok in s for tok in PLACEHOLDER_TOKENS):
                hits.append((prefix, s))

    for f in SCANNED_FIELDS:
        if f in cfg:
            walk(f, cfg[f])
    return hits


def _reducer_pass(out):
    p = Path(out) / "reports" / "d2_reduction_summary.json"
    return p.is_file() and json.loads(p.read_text()).get("integrity_status") == "PASS"


def _validator_pass(out):
    p = Path(out) / "reports" / "d2_validation.json"
    return p.is_file() and json.loads(p.read_text()).get("status") == "PASS"


def check_development_complete(root, dev_out):
    """Development prerequisites for authorizing IV: frozen dev + complete valid dev output."""
    root = Path(root); dev_out = Path(dev_out); b = []
    devman = root / "governance" / "OPAL_D2_DEVELOPMENT_FREEZE_MANIFEST.json"
    if not devman.is_file():
        b.append("development freeze manifest missing")
    else:
        m = json.loads(devman.read_text())
        if m.get("state") != "AUTHOR_FROZEN_D2_DEVELOPMENT":
            b.append(f"development not author-frozen (state={m.get('state')})")
        if "bundle" in m:
            from .freeze_bundle import verify_bundle
            if verify_bundle(m["bundle"], root)["status"] != "PASS":
                b.append("development freeze bundle integrity FAIL")
    if not (dev_out / "reports" / "generation_manifest.json").is_file():
        b.append("development generation manifest missing (dev not run)")
    if not _reducer_pass(dev_out):
        b.append("development reducer integrity not PASS")
    if not _validator_pass(dev_out):
        b.append("development validator not PASS")
    if not (dev_out / "models" / "development_model_artifact_manifest.json").is_file():
        b.append("development model-artifact manifest missing")
    if not (dev_out / "reports" / "OPAL_D2_IV_CONFIRMATORY_POWER_PROPOSAL.json").is_file():
        b.append("frozen power/sample-size proposal missing")
    return (not b), b


def check_iv_prereqs(root, dev_out=None, iv_cfg=None):
    """IV freeze prerequisites: development complete + IV config literal (no placeholders)."""
    root = Path(root); b = []
    dev_out = Path(dev_out) if dev_out else root / "outputs" / "opal_g3_d2_development"
    ok_dev, bd = check_development_complete(root, dev_out); b += bd
    cfg = json.loads(Path(iv_cfg).read_text()) if iv_cfg else json.loads((root / "config" / "opal_g3_d2_internal_validation.json").read_text())
    ph = scan_placeholders(cfg)
    if ph:
        b.append(f"IV config contains {len(ph)} placeholder/inherited field(s): {[p for p, _ in ph][:6]}")
    for req in ("parent_development_manifest_sha256", "parent_model_manifest_sha256"):
        if req not in cfg:
            b.append(f"IV config missing literal {req}")
    # IV seed must exist and be disjoint from development
    if "internal_validation" not in cfg.get("seeds", {}):
        b.append("IV seed missing")
    elif cfg["seeds"].get("internal_validation") == cfg["seeds"].get("development"):
        b.append("IV seed overlaps development seed")
    return (not b), b


def check_confirmatory_prereqs(root, dev_out=None, iv_out=None, conf_cfg=None):
    """Confirmatory freeze prerequisites: dev + IV complete, claim-survival, disjoint seeds, literal."""
    root = Path(root); b = []
    dev_out = Path(dev_out) if dev_out else root / "outputs" / "opal_g3_d2_development"
    iv_out = Path(iv_out) if iv_out else root / "outputs" / "opal_g3_d2_internal_validation"
    ok_iv, bi = check_iv_prereqs(root, dev_out); b += [f"(dev/IV) {x}" for x in bi]
    if not (iv_out / "reports" / "generation_manifest.json").is_file():
        b.append("IV output missing (IV not run)")
    if not _reducer_pass(iv_out):
        b.append("IV reducer integrity not PASS")
    if not _validator_pass(iv_out):
        b.append("IV validator not PASS")
    if not (iv_out / "reports" / "OPAL_D2_CLAIM_SURVIVAL_REPORT.json").is_file():
        b.append("claim-survival report missing")
    cfg = json.loads(Path(conf_cfg).read_text()) if conf_cfg else json.loads((root / "config" / "opal_g3_d2_confirmatory.json").read_text())
    ph = scan_placeholders(cfg)
    if ph:
        b.append(f"confirmatory config contains {len(ph)} placeholder field(s): {[p for p, _ in ph][:6]}")
    seeds = cfg.get("seeds", {})
    cs = seeds.get("confirmatory")
    if cs is None:
        b.append("confirmatory seed missing")
    elif cs in (seeds.get("development"), seeds.get("internal_validation")):
        b.append("confirmatory seed overlaps development or IV seed")
    if str(cfg.get("confirmatory_sample_size", "")).startswith("UNSET"):
        b.append("confirmatory sample size UNSET")
    return (not b), b
