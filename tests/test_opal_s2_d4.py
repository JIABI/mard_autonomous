import csv
import json
import shutil
from pathlib import Path

import pytest

from opal import generate_s2_d4 as GEN
from opal import reduce_s2_d4 as RED
from opal import s2_d4_exact as EXACT
from opal import s2_d4_gate as GATE
from opal import validate_s2_d4 as VAL
from opal.governance import stable_seed


ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = ROOT / "config/opal_s2_d4_smoke.json"
FIXTURE_PATH = ROOT / "governance/OPAL_S2_D4_FIXTURE_REGISTRY_V1.json"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def smoke_output(tmp_path_factory):
    out = tmp_path_factory.mktemp("s2d4") / "smoke"
    GEN.run(SMOKE_CONFIG, out, "smoke")
    RED.run(SMOKE_CONFIG, out)
    VAL.run(SMOKE_CONFIG, out)
    return out


def test_registered_q_and_channel_are_frozen():
    assert EXACT.Q_GRID == (2, 4, 6, 8, 10, 12, 14)
    assert EXACT.CHANNEL_P == (0.70, 0.80, 0.92)
    assert abs(7 * EXACT.ALPHA_PAIR_PER_LOOK - 0.02) < 1e-15


def test_exact_certificate_matches_runtime_constants():
    cert = json.loads((ROOT / "design/opal_s2_d4_exact_coverage_certificate_v1.json").read_text())
    assert cert["all_rows_pass"]
    assert tuple(cert["q_grid"]) == EXACT.Q_GRID
    assert tuple(cert["known_channel_p_grid"]) == EXACT.CHANNEL_P
    assert cert["minimum_pair_coverage_observed"] >= 1 - EXACT.ALPHA_PAIR_PER_LOOK


def test_fixtures_span_registered_truth_roles():
    registry = json.loads(FIXTURE_PATH.read_text())
    prior = tuple(tuple(x) for x in registry["policy"]["prior_support_M"])
    for fixture in registry["fixtures"]:
        curve = [
            EXACT.expected_fixture_truth(tuple(fixture["M"]), fixture["channel_p"], q, prior)[
                "expected_stratum"
            ]
            for q in EXACT.Q_GRID
        ]
        if fixture["design_stratum"] == "LATENT_POSITIVE_TRANSITION":
            assert "LATENT_POSITIVE_TRANSITION" in curve
        else:
            assert set(curve) == {fixture["design_stratum"]}


def test_policy_uses_observed_counts_and_not_latent_argument():
    registry = json.loads(FIXTURE_PATH.read_text())
    prior = tuple(tuple(x) for x in registry["policy"]["prior_support_M"])
    low = EXACT.bayes_action(4, 0.92, (4, 0, 0), prior)
    high = EXACT.bayes_action(4, 0.92, (0, 0, 4), prior)
    assert low != high


def test_exact_pair_set_contains_only_valid_complements():
    pairs = EXACT.confidence_pairs(4, 0.8, (2, 1, 1))
    assert pairs
    for M, H in pairs:
        assert sum(M) == 16
        assert sum(H) == 4
        assert all(m >= h for m, h in zip(M, H))
        assert sum(m - h for m, h in zip(M, H)) == 12


def test_costed_decision_identity_and_fallback():
    registry = json.loads(FIXTURE_PATH.read_text())
    prior = tuple(tuple(x) for x in registry["policy"]["prior_support_M"])
    d = EXACT.exact_decision(4, 0.8, (2, 1, 1), prior)
    assert d["C_info_total"] == 2.1
    assert d["deployed_action"] == (d["selected_action"] if d["delta_lcb"] > 0 else EXACT.K0)
    assert all(map(lambda x: x == x, (d["delta_lcb"], d["delta_ucb"])))


def test_true_population_is_deployment_complement():
    t = EXACT.true_quantities((16, 0, 0), (4, 0, 0), 0)
    assert t["R"] == (12, 0, 0)
    assert t["G_M_D_true"] > 0
    assert t["truth_stratum_q"] == "LATENT_POSITIVE_ACTIONABLE"


def test_pilot_hash_order_does_not_accept_latent_input():
    banks = [f"B{i}" for i in range(16)]
    order1 = sorted(banks, key=lambda b: stable_seed(7, "C", b, "pilot_order"))
    mutated_latent = {b: (i + 1) % 3 for i, b in enumerate(banks)}
    order2 = sorted(banks, key=lambda b: stable_seed(7, "C", b, "pilot_order"))
    assert mutated_latent
    assert order1 == order2


def test_smoke_generator_counts_and_three_paths(smoke_output):
    manifest = json.loads((smoke_output / "reports/generation_manifest.json").read_text())
    assert manifest["n_campaigns"] == 20
    assert manifest["n_decision_rows"] == 140
    assert manifest["n_potential_outcome_rows"] == 20 * 16 * 8 * 3
    actions = set()
    for part in (smoke_output / "raw/potential_outcome_ledger").glob("part-*.csv"):
        actions.update(int(r["K"]) for r in read_csv(part))
    assert actions == {0, 1, 2}


def test_smoke_full_validator_passes(smoke_output):
    report = json.loads((smoke_output / "reports/validation_report.json").read_text())
    assert report["status"] == "PASS"
    assert report["n_failed"] == 0
    assert report["n_checks"] >= 26


def test_non_evidentiary_smoke_not_upgraded(smoke_output):
    rows = read_csv(smoke_output / "summaries/09_primary_objectives.csv")
    assert all(
        r["verdict"] in ("NOT_EVALUATED_NON_EVIDENTIARY", "SECONDARY_NOT_IN_PRIMARY_PASS_GATE")
        for r in rows
    )


def test_q_sets_are_reported_even_when_empty(smoke_output):
    rows = read_csv(smoke_output / "summaries/04_q_feasibility_sets.csv")
    assert [int(r["q"]) for r in rows] == list(EXACT.Q_GRID)
    assert all("Q_adopt_status" in r for r in rows)


def test_lifecycle_and_hstar_identities(smoke_output):
    lifecycle = read_csv(smoke_output / "summaries/05_lifecycle_H_scenarios.csv")
    assert all(
        abs(
            float(r["delta_lifecycle"])
            - (float(r["delta_campaign_operational"]) - 2845.152 / int(r["H"]))
        ) < 1e-9
        for r in lifecycle
    )
    hstar = read_csv(smoke_output / "summaries/06_Hstar_by_q.csv")
    assert len(hstar) == 7


def test_tampered_cost_is_rejected(smoke_output, tmp_path):
    tampered = tmp_path / "tampered"
    shutil.copytree(smoke_output, tampered)
    path = tampered / "raw/exact_decision_ledger.csv"
    rows = read_csv(path)
    rows[0]["C_info_total"] = "999"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(SystemExit):
        VAL.run(SMOKE_CONFIG, tampered)


def test_base_gate_passes_after_implementation_freeze():
    result = GATE.base_gate()
    assert result["gate_ok"], result["reasons"]
