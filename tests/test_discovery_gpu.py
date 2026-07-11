"""N1 GPU-equivalence test — the gate for the CPU->GPU conversion.

Runs a FIXED batch of >=64 candidate pairs through the full Step-1 -> Step-4 path
on CPU-torch and CUDA-torch and asserts:
  * identical accept/reject decisions (bit-identical bool array),
  * identical ridge argmax indices (bit-identical int array),
  * descriptor values equal within fp64 tolerance (rtol 1e-9).

If a borderline pair flips due to float ordering, this test FAILS LOUDLY (we do
NOT loosen the tolerance) and prints the offending pair(s).

Skips with a loud message when CUDA is unavailable (e.g. on a CPU/MPS box) —
the invariant can only be gated where a GPU exists. Run this on the A100.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import discovery as D

N_PAIRS = 64
ASSAYS = list(D.ASSAYS.keys())

cuda_missing = not torch.cuda.is_available()
skip_reason = ("\n*** CUDA UNAVAILABLE — GPU-equivalence gate SKIPPED. "
               "Run this test on the A100 to certify the CPU<->GPU conversion. ***\n")


@pytest.mark.skipif(cuda_missing, reason=skip_reason)
@pytest.mark.parametrize("assay", ASSAYS)
def test_cpu_gpu_equivalence(assay):
    cpu = D.eval_fixed_batch(assay, N_PAIRS, seed=0, device=torch.device("cpu"))
    gpu = D.eval_fixed_batch(assay, N_PAIRS, seed=0, device=torch.device("cuda"))

    # 1. accept/reject decisions identical (bit-identical)
    flips = np.nonzero(cpu["accept"] != gpu["accept"])[0]
    if len(flips):
        for i in flips:
            print(f"[{assay}] pair {i} FLIPPED accept: cpu={cpu['accept'][i]} gpu={gpu['accept'][i]} "
                  f"chi2 cpu={cpu['chi2_survey'][i]:.12g}/gpu={gpu['chi2_survey'][i]:.12g} "
                  f"maxD cpu={cpu['max_delta'][i]:.12g}/gpu={gpu['max_delta'][i]:.12g}")
    assert len(flips) == 0, f"{assay}: {len(flips)} accept/reject flips across devices"

    # 2. ridge argmax indices identical
    assert np.array_equal(cpu["argmax"], gpu["argmax"]), \
        f"{assay}: ridge argmax differs across devices"

    # 3. descriptors equal within fp64 tolerance
    np.testing.assert_allclose(cpu["descriptors"], gpu["descriptors"], rtol=1e-9, atol=1e-12,
                               err_msg=f"{assay}: descriptors differ beyond fp64 tol")


@pytest.mark.skipif(cuda_missing, reason=skip_reason)
def test_gpu_stage_a_verdicts_unchanged():
    """Stage-A verdicts on CUDA must reproduce the CPU verdicts for all 5 controls."""
    exp = {"contrast_matching": "NOT_ADMITTED",
           "fixed_peak_distractor": "NOT_ADMITTED_ridge_immobile",
           "hidden_qstar_accumulation": "ADMITTED_mobile_ridge",
           "dose_limited_transient": "ADMITTED_mobile_ridge",
           "distractor_ffmin": "ADMITTED_mobile_ridge"}
    for name, want in exp.items():
        r = D.run_assay(name, n_target=200, seed=0, device="cuda")
        assert r["admission"].startswith(want), \
            f"{name}: got {r['admission']} on CUDA, expected {want}*"


def test_equivalence_harness_runs_on_cpu():
    """Sanity: the fixed-batch harness itself works on CPU (so the GPU path is a
    pure device swap). Always runs."""
    out = D.eval_fixed_batch("dose_limited_transient", N_PAIRS, seed=0, device=torch.device("cpu"))
    assert out["accept"].shape == (N_PAIRS,)
    assert out["argmax"].shape == (N_PAIRS,)
    assert out["descriptors"].shape == (N_PAIRS, len(D.DESCRIPTOR_NAMES))
    if cuda_missing:
        print(skip_reason)
