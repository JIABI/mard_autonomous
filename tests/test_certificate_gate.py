import numpy as np
import pandas as pd

from mrad.paper_v5.certificates import build_canonical_refinement, build_certificate_scan
from mrad.paper_v5.environment import make_bank_spec
from mrad.paper_v5.qualification import evaluate_gate


def _tiny_projection():
    rows = []
    for fit, scale in ((1, 1.0), (2, 0.9)):
        for i, coordinate in enumerate(("c1", "c2", "c3")):
            rows.append(dict(bank_id="QX", twin_id="QX_T1", episode=1, time=1,
                             coordinate=coordinate, fit_rep=fit, train_fold_id=fit,
                             evaluation_fold_id=3, projection_model_id="m",
                             projection_model_hash="h", training_sample_count=10,
                             prediction_is_out_of_fold=1, r_t=0.0, a_L=0.0,
                             a_A=scale * (i + 1) * 0.2, lambda_t=1.0))
    q = [dict(bank_id="QX", twin_id="QX_T1", episode=1, time=1, i=i, j=j,
              Q_ij=float(i == j)) for i in range(3) for j in range(3)]
    return pd.DataFrame(rows), pd.DataFrame(q)


def test_certificate_formula_and_alpha_monotonicity(config):
    trajectory, curvature = _tiny_projection()
    scan = build_certificate_scan(config, trajectory, curvature).sort_values("alpha")
    expected = np.maximum(
        scan.D_t - 2 * np.sqrt(scan.D_t) * scan.w_t - scan.eta_t, 0.0
    )
    assert np.allclose(scan.psi_t, expected)
    assert scan.w_t.is_monotonic_decreasing
    assert scan.psi_t.is_monotonic_increasing
    assert scan.covered.eq(1).all()


def test_refinement_rule_and_bound(config):
    trajectory, curvature = _tiny_projection()
    scan = build_certificate_scan(config, trajectory, curvature)
    refinement, coverage = build_canonical_refinement(config, scan)
    delta = refinement.J_refined - refinement.J_base
    assert (delta >= -1e-12).all()
    assert (delta + 1e-12 >= refinement.S_margin).all()
    assert (refinement.replacement_flag == refinement.S_margin.gt(0).astype(int)).all()
    assert coverage.covered.eq(1).all()


def test_gate_verdict_is_stage_conjunction(config):
    spec = make_bank_spec(config, "GX", "confirmatory", "Mobile non-substitutable")
    result = evaluate_gate(config, spec)
    if result["verdict"] == "ADMIT":
        assert result["a_pass"] and result["b_pass"] and result["c_pass"]
    assert result["reference"][0] + result["reference"][1] <= result["total"]
