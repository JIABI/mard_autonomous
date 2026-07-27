"""OPAL-FRONTIER G3-D6 Corrigendum V1 — production experiment common layer (implementation).

Reuses the FROZEN, design-certified D6 mechanism (continuous population, oracle classification, campaign score,
Clopper-Pearson, SHA-256 seed derivation) via ``design/frontier_d6/corrigendum_v1/d6c_common.py``. Adds only:

  * a SeedProvider that derives per-stream RNGs either from a PUBLIC namespace (smoke; SHA-256) or from a SECRET
    seed's bytes (formal calibration / validation; HMAC-SHA256). Secret bytes never leave the provider; only
    stream DIGESTS are ever exported.
  * a TRACE-producing scorer ``campaign_trace`` that emits the per-bank ledger AND returns a score numerically
    identical (== , tol 1e-12) to the frozen ``campaign_score`` (verified by ``scorer_equivalence``).
  * disjoint 4-way partition sampling, the order-statistic threshold rule, the risk-lock / validation gates,
    and the raw-ledger schema.

It NEVER reads the design-search / certification cache arrays as an experiment data source; those are frozen
design audit inputs only. The single binding claim is PC1_D6_NULL_RISK_CONTROL (exact CP UCB(NULL risk,
alpha=0.005) <= 0.05). Sensitivity is ESTIMATION_ONLY. M_primary = 1; the primary CP n is the number of
DISTINCT fixtures, never banks or pooled campaigns.
"""
from __future__ import annotations

import hashlib
import hmac
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_D6C_DIR = ROOT / "design" / "frontier_d6" / "corrigendum_v1"
sys.path.insert(0, str(_D6C_DIR))
sys.path.insert(0, str(ROOT / "src"))
import d6c_common as D6C                 # noqa: E402  (frozen mechanism — single source of truth)
from opal import frontier_d5_common as FC   # noqa: E402

# ---- frozen constants (loaded from the certified frozen config; never re-tuned here) ----
FROZEN_CONFIG = ROOT / "config" / "opal_frontier_g3_d6_corrigendum_v1_frozen.json"
STUDY_ID = "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1"
K0 = D6C.K0
BANKS_PER_CAMPAIGN = D6C.BANKS_PER_CAMPAIGN      # 200
M_PRIMARY = D6C.M_PRIMARY                        # 1
RISK_ALPHA = D6C.RISK_ALPHA                      # 0.005
FPR_TARGET = D6C.FPR_TARGET                      # 0.05
FALLBACK_TARGET = D6C.FALLBACK_TARGET            # 0.10
SENS_CI_HALFWIDTH_TARGET = D6C.SENS_CI_HALFWIDTH_TARGET
N_POS_CAL = 0

PARTITIONS = ("NULL_TUNING", "NULL_RISK_LOCK", "NULL_VALIDATION", "POSITIVE_VALIDATION")
PARTITION_REGIME = {"NULL_TUNING": "NULL_OPPORTUNITY", "NULL_RISK_LOCK": "NULL_OPPORTUNITY",
                    "NULL_VALIDATION": "NULL_OPPORTUNITY", "POSITIVE_VALIDATION": "POSITIVE_ACTIONABLE_OPPORTUNITY"}
FORMAL_COUNTS = {"NULL_TUNING": 140, "NULL_RISK_LOCK": 500, "NULL_VALIDATION": 400, "POSITIVE_VALIDATION": 500}
SCHEMA_VERSION = "D6_IMPL_V1"

# frozen-score identity: the trace scorer must reproduce this file's frozen campaign_score
FROZEN_SCORE_SRC = _D6C_DIR / "d6c_common.py"


def frozen_score_hash():
    return FC.sha_file(FROZEN_SCORE_SRC)


def load_frozen_config():
    return FC.load_json(FROZEN_CONFIG)


# ============================================================ seed provider (public SHA-256 or secret HMAC)
class SeedProvider:
    """Derives per-stream integer seeds. PUBLIC mode (smoke) uses SHA-256 of a public namespace; SECRET mode
    (formal calibration/validation) uses HMAC-SHA256 keyed by the secret seed bytes. Secret bytes are held only
    in-process and never exported, logged, or serialised; only stream DIGESTS (HMAC of the stream label, keyed by
    a *separate* audit key) are exportable for provenance."""

    def __init__(self, mode, public_namespace=None, secret_bytes=None, audit_commitment=None):
        assert mode in ("public", "secret")
        self.mode = mode
        self.public_namespace = public_namespace
        self._secret = secret_bytes
        self._audit_commitment = audit_commitment           # PUBLIC commitment; used only for audit digests
        if mode == "public":
            assert public_namespace and secret_bytes is None
        else:
            assert secret_bytes and public_namespace is None
            assert audit_commitment, "secret provider needs the PUBLIC commitment to derive audit stream digests"

    def stream_seed(self, *keys) -> int:
        if self.mode == "public":
            return D6C.seed_int(self.public_namespace, *keys)
        msg = "|".join(str(k) for k in keys).encode()
        return int.from_bytes(hmac.new(self._secret, msg, hashlib.sha256).digest()[:8], "big")

    def rng(self, *keys) -> np.random.Generator:
        return np.random.default_rng(self.stream_seed(*keys))

    def stream_digest(self, *keys) -> str:
        # a NON-secret digest of the stream label for the provenance ledger. In secret mode it is derived from
        # the PUBLIC commitment (NOT the secret bytes), so two formal runs with different commitments have
        # distinct audit stream digests while nothing about the secret leaks.
        if self.mode == "public":
            return FC.seed_hex(self.public_namespace, *keys)[:16]
        payload = "D6_AUDIT_STREAM|" + str(self._audit_commitment) + "|" + "|".join(str(k) for k in keys)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def campaign_seed_key(self, fixture_id):
        # first element is the (secret- or public-) derived campaign stream seed; never logged in plaintext
        return (self.stream_seed("CAMPAIGN_GENERATION"), fixture_id, 0)

    def drop_secret(self):
        """Release the reference to the secret bytes after a run (no claim of physical memory erasure)."""
        self._secret = None


def commitment_of_bytes(secret_bytes: bytes) -> str:
    return hashlib.sha256(secret_bytes).hexdigest()


def read_seed_file(path: Path) -> bytes:
    """Read an EXTERNAL secret seed file (must live outside the repository). Returns raw bytes; the caller keeps
    only the SHA-256 commitment. Never copy, print, or log the content."""
    p = Path(path).resolve()
    if str(p).startswith(str(ROOT)):
        raise ValueError("SEED_FILE_INSIDE_REPOSITORY_REJECTED")
    return p.read_bytes()


# ============================================================ frozen mechanism reuse
load_frozen_gmap = D6C.load_frozen_gmap
oracle = D6C.oracle
classify = D6C.classify
fixture_id = D6C.fixture_id
threshold_class = D6C.threshold_class
cp_upper = FC.cp_upper
cp_lower = FC.cp_lower
CONT_AXES = D6C.CONT_AXES
AXIS_ORDER = D6C.AXIS_ORDER
_REGIME_CODE = D6C._REGIME_CODE


def kmax(n, alpha=RISK_ALPHA):
    k = 0
    while k <= n and FC.cp_upper(k, n, alpha) <= FPR_TARGET:
        k += 1
    return k - 1


def sample_partition(n, regime, g, batch=500_000, max_draws=2_000_000_000):
    """Exact-n distinct fixtures of `regime` with oracle fixed_K==1, driven by the provided Generator `g`
    (public- or secret-seeded). Reuses the frozen vectorised oracle. Returns (fixtures, audit) or raises."""
    want = _REGIME_CODE[regime]
    out, ids, attempts, accepted = [], set(), 0, 0
    while len(out) < n and attempts < max_draws:
        b = min(batch, max_draws - attempts)
        if b <= 0:
            break
        cols, nd = D6C._draw_params(g, b)
        attempts += b
        oqb = D6C.oracle_batch(cols["p_match"], cols["under_penalty"], cols["over_penalty"],
                               cols["common_success_shift"], cols["routing_cost_multiplier"], cols["signal_p"], nd)
        code = D6C.classify_batch(oqb)
        sel = np.where((code == want) & (oqb["fixed_K"] == 1))[0]
        accepted += len(sel)
        for i in sel:
            c = {a: float(cols[a][i]) for a in AXIS_ORDER}
            c["need_dist"] = nd[i]
            fid = fixture_id(c)
            if fid in ids:
                continue
            ids.add(fid); c["fixture_id"] = fid; c["G_M"] = float(oqb["G_M"][i]); c["regime"] = regime
            out.append(c)
            if len(out) >= n:
                break
    if len(out) < n:
        raise RuntimeError(f"D6_FORMAL_{regime}_SAMPLING_NOT_FEASIBLE: requested {n}, returned {len(out)} "
                           f"after {attempts} draws")
    audit = {"regime": regime, "requested_n": n, "returned_n": len(out), "attempts": attempts,
             "acceptance_rate": accepted / max(1, attempts), "unique_parameter_hashes": len(ids),
             "all_distinct": len(ids) == len(out), "oracle_fixed_K": 1}
    return out, audit


# ============================================================ trace-producing scorer (== frozen campaign_score)
def campaign_trace(c, gmap, seed_key):
    """Reproduce the frozen d6c_common.campaign_score EXACTLY (same RNG draw order) while emitting the per-bank
    ledger. The policy sees only the survey signal + the frozen global model (deployment-isomorphic); the latent
    need and potential outcomes are EVALUATION-ONLY.

    Returns (score, banks) where banks is a list of per-bank dicts and score == campaign_score(c,gmap,seed_key).
    """
    nd = np.asarray(c["need_dist"]); sp = c["signal_p"]; off = (1 - sp) / 2
    lik = np.array([[sp if s == n else off for s in range(3)] for n in range(3)])
    likc = lik.cumsum(1)
    ps = np.array([[FC.p_success(n, k, c["p_match"], c["under_penalty"], c["over_penalty"], c["common_success_shift"])
                    for k in range(3)] for n in range(3)])
    oc = FC._opcost(c["routing_cost_multiplier"])
    rng = FC.rng_for(*seed_key)
    N = BANKS_PER_CAMPAIGN
    needs = rng.choice(3, size=N, p=nd)                                   # LATENT (evaluation-only)
    u = rng.random(N); sig = (u[:, None] > likc[needs]).sum(1)           # OBSERVABLE survey signal
    uo = rng.random(N); succ = (uo[:, None] <= ps[needs]).astype(float)  # POTENTIAL OUTCOMES (evaluation-only)
    truenet = FC.SV * succ - oc[None, :]
    est = gmap[sig] + rng.normal(0, FC.SIGMA_PLAN, size=(N, 3))          # DECISION input (signal + frozen model)
    chosen = est.argmax(1); ar = np.arange(N)
    delta = truenet[ar, chosen] - truenet[ar, K0]
    score = float(delta.mean())
    banks = [{"bank_index": int(i), "signal_observable": int(sig[i]), "chosen_action_K": int(chosen[i]),
              "baseline_action_K0": K0, "need_latent_eval_only": int(needs[i]),
              "success_chosen_eval_only": float(succ[i, chosen[i]]), "success_K0_eval_only": float(succ[i, K0]),
              "truenet_chosen_eval_only": float(truenet[i, chosen[i]]), "truenet_K0_eval_only": float(truenet[i, K0]),
              "greedy_delta_eval_only": float(delta[i])} for i in range(N)]
    return score, banks


def scorer_equivalence(n_checks=200, seed_namespace="D6_SCORER_EQUIV"):
    """Prove campaign_trace reproduces the frozen campaign_score to <=1e-12 over many fixtures/seeds."""
    g = D6C.rng(seed_namespace)
    gmap = load_frozen_gmap()
    max_abs = 0.0
    for j in range(n_checks):
        c = D6C.sample_fixture(g); c["fixture_id"] = fixture_id(c)
        key = ("D6_SCORER_EQUIV_CAMP", c["fixture_id"], j)
        s_frozen = D6C.campaign_score(c, gmap, key)
        s_trace, banks = campaign_trace(c, gmap, key)
        max_abs = max(max_abs, abs(s_frozen - s_trace))
        assert len(banks) == BANKS_PER_CAMPAIGN
    return {"n_checks": n_checks, "max_abs_diff": max_abs, "equivalent": max_abs <= 1e-12,
            "frozen_score_source_sha256": frozen_score_hash()}


# ============================================================ threshold selection / gates (frozen algorithm)
def select_tau(tuning_scores):
    """Order-statistic class {-inf} U sorted(unique tuning scores) U {+inf}; lowest tau with tuning CP-UCB
    (alpha=0.005) <= 0.05. Returns (tau, kmax_tune, feasible)."""
    n = len(tuning_scores)
    km = kmax(n)
    if km < 0:
        return None, km, False                                   # even 0 flags not certifiable at this n
    st = np.sort(np.asarray(tuning_scores, float))
    tau = float(D6C.NEG_INF if km >= n else st[n - 1 - km])
    return tau, km, True


def risk_lock(lock_scores, tau):
    n = len(lock_scores); k = int((np.asarray(lock_scores) > tau).sum())
    ucb = FC.cp_upper(k, n, RISK_ALPHA)
    return {"n": n, "k": k, "ucb": ucb, "active_diagnostic": bool(ucb <= FPR_TARGET),
            "fallback": None if ucb <= FPR_TARGET else "ALWAYS_FIXED_K"}


def null_validation(val_scores, tau):
    n = len(val_scores); k = int((np.asarray(val_scores) > tau).sum())
    ucb = FC.cp_upper(k, n, RISK_ALPHA)
    return {"n": n, "k": k, "ucb": ucb, "risk_controlled": bool(ucb <= FPR_TARGET)}


def positive_sensitivity(pos_scores, tau, ci_level=0.95):
    n = len(pos_scores); k = int((np.asarray(pos_scores) > tau).sum())
    a = (1 - ci_level) / 2
    lo, hi = FC.cp_lower(k, n, a), FC.cp_upper(k, n, a)
    return {"n": n, "k": k, "point": k / n, "ci_lo": lo, "ci_hi": hi, "ci_halfwidth": (hi - lo) / 2.0,
            "role": "ESTIMATION_ONLY"}
