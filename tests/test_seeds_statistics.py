import numpy as np

from mrad.paper_v5.seeds import derive_seed
from mrad.paper_v5.statistics import (
    agresti_min_paired_ci,
    clopper_pearson_upper,
    roc_auc_rank,
    student_t_ci,
)


def test_hierarchical_seed_is_deterministic_and_order_sensitive():
    assert derive_seed(7, "bank", 1) == derive_seed(7, "bank", 1)
    assert derive_seed(7, "bank", 1) != derive_seed(7, 1, "bank")
    assert derive_seed(8, "bank", 1) != derive_seed(7, "bank", 1)


def test_student_t_uses_sample_standard_deviation():
    mean, low, high = student_t_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean == 3.0
    assert np.isclose(mean - low, high - mean)
    assert high - low > 0


def test_paired_interval_and_binomial_bound_are_valid():
    estimate, low, high = agresti_min_paired_ci(256, 142, 21)
    assert np.isclose(estimate, (142 - 21) / 256)
    assert -1 <= low < estimate < high <= 1
    assert np.isclose(clopper_pearson_upper(0, 100), 1 - 0.05 ** (1 / 100))


def test_rank_auc_handles_ties():
    auc = roc_auc_rank([0, 0, 1, 1], [0.0, 0.5, 0.5, 1.0])
    assert np.isclose(auc, 0.875)
