import numpy as np

from mrad.paper_v5.environment import make_bank_spec, simulate_episode
from mrad.paper_v5.registry import all_registered_specs, build_twin_registry


def test_registered_split_counts(config):
    specs = all_registered_specs(config)
    registry = build_twin_registry(config, specs)
    assert len(registry) == 568
    assert registry.split_role.value_counts().to_dict() == {
        "evaluation": 200,
        "drift": 200,
        "nuisance-fit": 68,
        "training": 52,
        "calibration": 48,
    }


def test_class_is_fixed_before_outcomes(config):
    a = make_bank_spec(config, "X001", "confirmatory", "Boundary")
    b = make_bank_spec(config, "X001", "confirmatory", "Boundary")
    assert a == b
    assert a.bank_class == "Boundary"
    assert not hasattr(a, "realized_policy_gain")


def test_substitutable_motion_has_no_unannounced_shock(config):
    spec = make_bank_spec(config, "X002", "confirmatory", "Mobile substitutable")
    episode = simulate_episode(config, spec, 1)
    expected = np.vstack([
        np.asarray(spec.base) + t * np.asarray(spec.velocity) for t in (1, 2, 3)
    ])
    assert np.allclose(episode.ridge, expected)


def test_curvature_is_symmetric_psd(config):
    spec = make_bank_spec(config, "X003", "confirmatory", "Mobile non-substitutable")
    episode = simulate_episode(config, spec, 1)
    for matrix in episode.curvature:
        assert np.allclose(matrix, matrix.T)
        assert np.linalg.eigvalsh(matrix).min() >= -1e-12
