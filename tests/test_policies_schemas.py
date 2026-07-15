import numpy as np

from mrad.paper_v5.environment import make_bank_spec, simulate_episode
from mrad.paper_v5.policies import POLICY_INFORMATION_SETS, policy_actions
from mrad.paper_v5.schemas import columns_for, expected_source_rows


def test_policy_information_sets_are_declared_and_distinct():
    assert len(POLICY_INFORMATION_SETS) == 9
    assert len(set(POLICY_INFORMATION_SETS.values())) == 9


def test_routing_identities(config):
    spec = make_bank_spec(config, "PX", "confirmatory", "Mobile non-substitutable")
    record = simulate_episode(config, spec, 1)
    gated, _, _ = policy_actions(config, spec, record, "MRAD_gated", "ADMIT", 1)
    ungated, _, _ = policy_actions(config, spec, record, "MRAD_ungated", "ADMIT", 1)
    assert np.allclose(gated, ungated)
    gated_reject, _, _ = policy_actions(config, spec, record, "MRAD_gated", "REJECT", 1)
    fallback, _, _ = policy_actions(config, spec, record, "frozen_fallback", "REJECT", 1)
    assert np.allclose(gated_reject, fallback)


def test_v52_and_compatibility_schema_changes(config):
    assert "action_accepted" in columns_for(9, "paper_v5_2_complete")
    assert "action_accepted" not in columns_for(9, "frozen_v5_compat")
    rows = expected_source_rows(config, "paper_v5_2_complete")
    assert rows[5] == 9000
    assert rows[6] == 13500
    assert rows[9] == 3000
    assert rows[10] == 6000
