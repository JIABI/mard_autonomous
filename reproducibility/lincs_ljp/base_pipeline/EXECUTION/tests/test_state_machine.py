"""Synthetic/adversarial tests for the sealed runner state boundary."""

from __future__ import annotations

import json
import hashlib
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from RETURN_CONTRACT.safe_return_contract import (
    PACKABLE_FILES,
    validate_return_directory,
)
from RETURN_CONTRACT.synthetic_fixtures import _aggregate_for_route
from RETURN_CONTRACT.validate_return_archive import validate_archive
from EXECUTION import run_gate1 as runner_module
from EXECUTION import state_machine as state_module
from EXECUTION.run_gate1 import _FixedProductionBackendLoader
from EXECUTION.safe_payload_projector import (
    project_certification_payload,
    project_final_payload,
    project_support_payload,
)
from EXECUTION.state_machine import (
    BACKEND_PROTOCOL_ID,
    BackendStageResult,
    Gate1Engine,
    SafeRunnerError,
    StageAccessCapability,
    StageContext,
    StageValueGrant,
    UnavailableProductionBackend,
    _certification_passes,
)
from EXECUTION.tests.test_safe_payload_projector import (
    RULE_SHA256,
    _outcome_projection,
    _plain,
    _support_projection,
)
from gate1model.projections import (
    _make_outcome_projection,
    _make_support_projection,
)


class SimulatedPowerLoss(BaseException):
    pass


def _fixture(route: str) -> dict:
    return _aggregate_for_route(route)


def _scripted_support_projection(partition: str, *, passed: bool):
    projection = _support_projection(partition)
    if passed:
        return projection
    row = _plain(projection.return_row)
    row.update(
        {
            "activated_components": 0,
            "activated_primary_episodes": 0,
            "component_equal_activation_fraction": 0.0,
            "represented_groups": 0,
            "represented_batches": 0,
            "represented_cells": 0,
            "max_component_equal_action_weight_share": None,
        }
    )
    return _make_support_projection(row, dict(projection.provenance))


def _scripted_outcome_projection(partition: str, route: str):
    projection = _outcome_projection(partition)
    row = _plain(projection.return_row)
    fixture_key = "certification" if partition == "CERTIFICATION" else "final"
    source = _fixture(route)[fixture_key]
    for key in (
        "evaluated_components",
        "activated_components",
        "selected_primary_episodes",
        "selected_unevaluable_primary_episodes",
        "fdp_ucb",
        "value_lcb",
        "twelve_group_diagnostics",
    ):
        row[key] = source[key]
    return _make_outcome_projection(row, dict(projection.provenance))


class ScriptedSyntheticBackend:
    backend_mode = "SYNTHETIC_TEST_ONLY"
    backend_protocol_id = "SYNTHETIC_TEST_ONLY"

    def __init__(
        self,
        *,
        structural_routes: tuple[str, ...] = ("GO_STRUCTURAL_PREFLIGHT",),
        development_route: str = "GO_DEVELOPMENT_RULE_FROZEN",
        support_route: str = "PASS",
        certification_route: str = "PASS",
        final_route: str = "FINAL_PASS_COMPLETE_CASE_ONLY",
        crash_stage: str | None = None,
        forge_stage: str | None = None,
        omit_access_stage: str | None = None,
        mutate_package_stage: str | None = None,
        error_stage: str | None = None,
        forbidden_access_stage: str | None = None,
        outbox_attack: str | None = None,
        print_stage: str | None = None,
        mutate_inputs_stage: str | None = None,
        mutate_prior_stage: str | None = None,
        bare_mapping_stage: str | None = None,
        replace_support_for_certification: bool = False,
        replace_certification_for_final: bool = False,
    ):
        self.structural_routes = list(structural_routes)
        self.development_route = development_route
        self.support_route = support_route
        self.certification_route = certification_route
        self.final_route = final_route
        self.crash_stage = crash_stage
        self.forge_stage = forge_stage
        self.omit_access_stage = omit_access_stage
        self.mutate_package_stage = mutate_package_stage
        self.error_stage = error_stage
        self.forbidden_access_stage = forbidden_access_stage
        self.outbox_attack = outbox_attack
        self.print_stage = print_stage
        self.mutate_inputs_stage = mutate_inputs_stage
        self.mutate_prior_stage = mutate_prior_stage
        self.bare_mapping_stage = bare_mapping_stage
        self.replace_support_for_certification = replace_support_for_certification
        self.replace_certification_for_final = replace_certification_for_final
        self.calls = {
            stage: 0
            for stage in (
                "STRUCTURAL",
                "DEVELOPMENT",
                "SUPPORT",
                "CERTIFICATION",
                "FINAL",
            )
        }
        self.final_phase_seen: str | None = None
        self.failed_capability: StageAccessCapability | None = None
        self.support_payload = None
        self.certification_payload = None

    def _seal(
        self,
        stage: str,
        context: StageContext,
        capability: StageAccessCapability,
        payload: dict,
        *,
        claim_all: bool,
        projected_payload: object | None = None,
    ) -> BackendStageResult:
        self.calls[stage] += 1
        (context.active_artifact_dir / "PRIVATE_ARTIFACT.bin").write_bytes(
            f"synthetic-{stage}".encode("ascii")
        )
        claims = list(capability.allowed_access) if claim_all else []
        if self.omit_access_stage == stage and claims:
            claims.pop()
        for partition, timepoint in claims:
            capability._claim_for_synthetic_test(partition, timepoint)
        if self.forbidden_access_stage == stage:
            capability._claim_for_synthetic_test("FINAL_LOCK", "M_72H_OUTCOME")
        if self.mutate_package_stage == stage:
            (context.inputs_root.parent / "IMMUTABLE_PACKAGE_FILE.txt").write_text(
                "mutated-by-backend\n", encoding="ascii"
            )
        if self.mutate_inputs_stage == stage:
            (context.inputs_root / "partial_source.bin").write_bytes(
                b"backend-mutated-source"
            )
        if self.mutate_prior_stage == stage and context.prior_artifact_dirs:
            prior_file = next(context.prior_artifact_dirs[0].rglob("*.bin"))
            os.chmod(prior_file, 0o600)
            prior_file.write_bytes(prior_file.read_bytes() + b"tamper")
        if self.outbox_attack is not None and stage == "DEVELOPMENT":
            outbox = context.inputs_root.parent / "OUTBOX"
            first_return = outbox / "RETURN_000001"
            if self.outbox_attack == "root_secret":
                (outbox / "SECRET.txt").write_text(
                    "PRIVATE_OUTBOX_SECRET\n", encoding="ascii"
                )
            elif self.outbox_attack == "modify_old_return":
                target = first_return / "RETURN" / "RETURN_STATUS.json"
                target.write_bytes(target.read_bytes() + b"PRIVATE_OUTBOX_SECRET")
            elif self.outbox_attack == "add_old_return_file":
                (first_return / "SECRET.txt").write_text(
                    "PRIVATE_OUTBOX_SECRET\n", encoding="ascii"
                )
            else:
                raise AssertionError("unknown synthetic outbox attack")
        if self.print_stage == stage:
            print("PRIVATE_BACKEND_STDOUT_SECRET")
            os.write(2, b"PRIVATE_BACKEND_STDERR_SECRET\n")
        if self.error_stage == stage:
            self.failed_capability = capability
            raise RuntimeError("synthetic private exception must never escape")
        if self.crash_stage == stage:
            raise SimulatedPowerLoss(stage)
        if self.bare_mapping_stage == stage:
            result = capability.seal(payload)
        else:
            result = (
                capability.seal(payload)
                if projected_payload is None
                else capability.seal_projected_payload(projected_payload)
            )
        if self.forge_stage == stage:
            return BackendStageResult(
                result.safe_payload,
                result.access_receipt,
                result._token,
                result._projected_payload,
            )
        return result

    def structural(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        route = (
            self.structural_routes.pop(0)
            if self.structural_routes
            else "GO_STRUCTURAL_PREFLIGHT"
        )
        payload = {"structural": _fixture(route)["structural"]}
        if route == "GO_STRUCTURAL_PREFLIGHT":
            capability._bind_source_manifest_for_synthetic_test(
                hashlib.sha256(b"synthetic-six-source-manifest").hexdigest()
            )
        return self._seal(
            "STRUCTURAL",
            context,
            capability,
            payload,
            claim_all=route != "HOLD_STRUCTURAL_PREFLIGHT",
        )

    def development(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        aggregate = _fixture(self.development_route)
        development = aggregate["development"]
        if development["artifact_hashes"]["rule_manifest_sha256"] is not None:
            development["artifact_hashes"]["rule_manifest_sha256"] = RULE_SHA256
        payload = {
            "development": development,
            "baseline_registry": aggregate["baseline_registry"],
        }
        early = self.development_route in {
            "STOP_SPLIT_OR_CROSSFIT_LEAKAGE",
            "STOP_NUMERICAL_ENVIRONMENT",
            "STOP_NUMERICAL_CONTRACT",
        }
        return self._seal(
            "DEVELOPMENT", context, capability, payload, claim_all=not early
        )

    def support(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        certification = _scripted_support_projection(
            "CERTIFICATION", passed=self.support_route != "STOP"
        )
        final_lock = _scripted_support_projection(
            "FINAL_LOCK", passed=self.support_route != "STOP"
        )
        self.support_payload = project_support_payload(
            certification,
            final_lock,
        )
        return self._seal(
            "SUPPORT",
            context,
            capability,
            {},
            claim_all=True,
            projected_payload=self.support_payload,
        )

    def certification(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        route = (
            "FINAL_PASS_COMPLETE_CASE_ONLY"
            if self.certification_route == "PASS"
            else self.certification_route
        )
        if self.support_payload is None:
            raise AssertionError("SUPPORT payload not retained")
        support_payload = self.support_payload
        if self.replace_support_for_certification:
            support_payload = project_support_payload(
                self.support_payload._certification_projection,
                self.support_payload._final_lock_projection,
            )
        outcome = _scripted_outcome_projection("CERTIFICATION", route)
        self.certification_payload = project_certification_payload(
            support_payload,
            outcome,
        )
        return self._seal(
            "CERTIFICATION",
            context,
            capability,
            {},
            claim_all=True,
            projected_payload=self.certification_payload,
        )

    def final(
        self, context: StageContext, capability: StageAccessCapability
    ) -> BackendStageResult:
        self.final_phase_seen = context.phase_at_call
        if self.support_payload is None or self.certification_payload is None:
            raise AssertionError("prior projected payload not retained")
        certification_payload = self.certification_payload
        if self.replace_certification_for_final:
            certification_payload = project_certification_payload(
                self.support_payload,
                self.certification_payload._outcome_projection,
            )
        outcome = _scripted_outcome_projection("FINAL_LOCK", self.final_route)
        projected = project_final_payload(
            self.support_payload,
            certification_payload,
            outcome,
        )
        return self._seal(
            "FINAL",
            context,
            capability,
            {},
            claim_all=True,
            projected_payload=projected,
        )


class DirectClaimProductionBackend:
    backend_mode = "PRODUCTION"
    backend_protocol_id = BACKEND_PROTOCOL_ID

    def _forbidden(self, capability: StageAccessCapability):
        partition, timepoint = capability.allowed_access[0]
        capability.claim(partition, timepoint)
        raise AssertionError("direct production claim unexpectedly succeeded")

    def structural(self, context, capability):
        del context
        return self._forbidden(capability)

    development = structural
    support = structural
    certification = structural
    final = structural


class RunnerCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "IMMUTABLE_PACKAGE_FILE.txt").write_text(
            "frozen\n", encoding="ascii"
        )
        (self.root / "INPUTS").mkdir()
        (self.root / "INPUTS" / "partial_source.bin").write_bytes(b"source-v1")

    def tearDown(self) -> None:
        # Restore owner permissions so TemporaryDirectory can clean synthetic fixtures.
        for directory, names, files in os.walk(self.root, topdown=False):
            for name in files:
                try:
                    os.chmod(Path(directory) / name, 0o600)
                except OSError:
                    pass
            for name in names:
                try:
                    os.chmod(Path(directory) / name, 0o700)
                except OSError:
                    pass
        self.temporary.cleanup()

    def engine(self, backend: ScriptedSyntheticBackend) -> Gate1Engine:
        return Gate1Engine._for_synthetic_tests(self.root, backend)

    def assert_runner_code(self, expected: str, call) -> None:
        with self.assertRaises(SafeRunnerError) as caught:
            call()
        self.assertEqual(caught.exception.code, expected)

    def advance_to_structural_go(self, backend: ScriptedSyntheticBackend) -> None:
        first = self.engine(backend).advance()
        self.assertEqual(first.route, "GO_STRUCTURAL_PREFLIGHT")
        self.assertFalse(first.terminal)

    def latest_state(self) -> dict:
        head = json.loads(
            (self.root / ".gate1_runtime" / "HEAD.json").read_text(encoding="ascii")
        )
        ledger = (
            self.root / ".gate1_runtime" / "ledger" / f"{head['sequence']:06d}.json"
        )
        return json.loads(ledger.read_text(encoding="ascii"))["state"]

    def publication(self, index: int) -> Path:
        return self.root / "OUTBOX" / f"RETURN_{index:06d}"

    def custody_snapshot(self) -> tuple[tuple[object, ...], ...]:
        rows: list[tuple[object, ...]] = []
        for root_name in (
            ".gate1_runtime/HEAD.json",
            ".gate1_runtime/ledger",
            "OUTBOX",
        ):
            root = self.root / root_name
            if not root.exists():
                rows.append((root_name, "MISSING"))
                continue
            descendants = tuple(sorted(root.rglob("*"))) if root.is_dir() else ()
            for path in (root, *descendants):
                relative = path.relative_to(self.root).as_posix()
                info = path.lstat()
                if path.is_dir():
                    rows.append((relative, "D", stat.S_IMODE(info.st_mode)))
                else:
                    rows.append(
                        (
                            relative,
                            "F",
                            stat.S_IMODE(info.st_mode),
                            hashlib.sha256(path.read_bytes()).hexdigest(),
                        )
                    )
        return tuple(rows)

    def rewrite_ledger_chain(self, mutator) -> None:
        ledger = self.root / ".gate1_runtime" / "ledger"
        previous = "0" * 64
        paths = sorted(ledger.glob("*.json"))
        for sequence, path in enumerate(paths, start=1):
            entry = json.loads(path.read_text(encoding="ascii"))
            body = {key: value for key, value in entry.items() if key != "entry_sha256"}
            mutator(sequence, body)
            body["previous_sha256"] = previous
            digest = hashlib.sha256(
                state_module.canonical_json_bytes(body)
            ).hexdigest()
            body["entry_sha256"] = digest
            os.chmod(path, 0o600)
            path.write_bytes(state_module.canonical_json_bytes(body))
            os.chmod(path, 0o400)
            previous = digest
        head_path = self.root / ".gate1_runtime" / "HEAD.json"
        head = json.loads(head_path.read_text(encoding="ascii"))
        head["entry_sha256"] = previous
        head_path.write_bytes(state_module.canonical_json_bytes(head))

    def certification_outcome(self) -> dict:
        return _fixture("FINAL_PASS_COMPLETE_CASE_ONLY")["certification"]

    def test_certification_zero_denominator_is_honest_nonpass_before_extrema(
        self,
    ) -> None:
        outcome = self.certification_outcome()
        diagnostics = outcome["twelve_group_diagnostics"]
        diagnostics["zero_absolute_contribution_denominator"] = True
        diagnostics["absolute_contribution_share_min"] = None
        diagnostics["absolute_contribution_share_max"] = None
        self.assertFalse(_certification_passes(outcome))

    def test_certification_zero_remaining_is_honest_nonpass_before_extrema(
        self,
    ) -> None:
        outcome = self.certification_outcome()
        diagnostics = outcome["twelve_group_diagnostics"]
        diagnostics["zero_remaining_episode_component"] = True
        diagnostics["leave_one_group_out_value_min"] = None
        diagnostics["leave_one_group_out_value_max"] = None
        self.assertFalse(_certification_passes(outcome))

    def test_certification_false_flags_require_all_finite_numeric_extrema(self) -> None:
        fields = (
            "absolute_contribution_share_min",
            "absolute_contribution_share_max",
            "leave_one_group_out_value_min",
            "leave_one_group_out_value_max",
        )
        invalid_values = (None, True, False, float("nan"), float("inf"), -float("inf"))
        for field in fields:
            for invalid in invalid_values:
                with self.subTest(field=field, invalid=invalid):
                    outcome = self.certification_outcome()
                    outcome["twelve_group_diagnostics"][field] = invalid
                    self.assert_runner_code(
                        "BACKEND_SAFE_PAYLOAD_INVALID",
                        lambda outcome=outcome: _certification_passes(outcome),
                    )

    def test_certification_rejects_pseudonumeric_main_bounds_and_flag_tamper(
        self,
    ) -> None:
        for field in ("fdp_ucb", "value_lcb"):
            for invalid in (True, False, float("nan"), float("inf"), -float("inf")):
                with self.subTest(field=field, invalid=invalid):
                    outcome = self.certification_outcome()
                    outcome[field] = invalid
                    self.assert_runner_code(
                        "BACKEND_SAFE_PAYLOAD_INVALID",
                        lambda outcome=outcome: _certification_passes(outcome),
                    )
        for field in (
            "zero_absolute_contribution_denominator",
            "zero_remaining_episode_component",
        ):
            for invalid in (None, 0, 1, "false"):
                with self.subTest(field=field, invalid=invalid):
                    outcome = self.certification_outcome()
                    outcome["twelve_group_diagnostics"][field] = invalid
                    self.assert_runner_code(
                        "BACKEND_SAFE_PAYLOAD_INVALID",
                        lambda outcome=outcome: _certification_passes(outcome),
                    )

    def test_certification_rejects_internally_reversed_extrema(self) -> None:
        for minimum, maximum in (
            ("absolute_contribution_share_min", "absolute_contribution_share_max"),
            ("leave_one_group_out_value_min", "leave_one_group_out_value_max"),
        ):
            with self.subTest(minimum=minimum):
                outcome = self.certification_outcome()
                diagnostics = outcome["twelve_group_diagnostics"]
                diagnostics[minimum], diagnostics[maximum] = 0.4, 0.3
                self.assert_runner_code(
                    "BACKEND_SAFE_PAYLOAD_INVALID",
                    lambda outcome=outcome: _certification_passes(outcome),
                )

    def test_two_advances_run_structural_then_auto_cert_final(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.assertEqual(state_module.MAX_ADVANCE_INVOCATIONS, 2)
        first = self.engine(backend).advance()
        self.assertEqual(
            (first.stage, first.route, first.return_index),
            ("STRUCTURAL", "GO_STRUCTURAL_PREFLIGHT", 1),
        )
        second = self.engine(backend).advance()
        self.assertEqual(second.route, "FINAL_PASS_COMPLETE_CASE_ONLY")
        self.assertTrue(second.terminal)
        self.assertEqual(second.return_index, 2)
        self.assertEqual(
            backend.calls,
            {
                "STRUCTURAL": 1,
                "DEVELOPMENT": 1,
                "SUPPORT": 1,
                "CERTIFICATION": 1,
                "FINAL": 1,
            },
        )
        self.assertEqual(backend.final_phase_seen, "FINAL_STARTED")
        self.assertEqual(self.latest_state()["phase"], "TERMINAL")
        self.assertEqual(self.latest_state()["advance_invocation_count"], 2)
        validated = validate_return_directory(self.publication(2) / "RETURN")
        self.assertEqual(validated.route, "FINAL_PASS_COMPLETE_CASE_ONLY")
        return_root = self.publication(2) / "RETURN"
        status = json.loads((return_root / "RETURN_STATUS.json").read_text())
        aggregate = json.loads(
            (return_root / "SAFE_AGGREGATES.json").read_text()
        )
        self.assertEqual(status["claim_ceiling"], "COMPLETE_CASE_ONLY")
        self.assertEqual(status["missing_only_generalization"], "NOT_CLAIMED")
        self.assertEqual(
            aggregate["structural"]["primary_totals"],
            {"components": 105, "direct_ids": 105, "episodes": 4049},
        )
        self.assertNotIn("known70", json.dumps(aggregate, sort_keys=True))

    def test_third_advance_is_rejected_without_state_outbox_or_backend_mutation(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        self.engine(backend).advance()
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        with (
            mock.patch.object(state_module, "_inputs_tree_digest") as input_access,
            mock.patch.object(
                state_module._PrivateStore, "_verify_receipts"
            ) as artifact_access,
            mock.patch.object(
                state_module._PrivateStore, "_verify_outbox"
            ) as outbox_access,
        ):
            replay = self.engine(backend).advance()
        self.assertEqual(replay.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)
        input_access.assert_not_called()
        artifact_access.assert_not_called()
        outbox_access.assert_not_called()

    def test_two_claim_edges_are_monotone_and_bound_to_stage_start(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        self.engine(backend).advance()
        entries = [
            json.loads(path.read_text(encoding="ascii"))
            for path in sorted(
                (self.root / ".gate1_runtime" / "ledger").glob("*.json")
            )
        ]
        counts = [entry["state"]["advance_invocation_count"] for entry in entries]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(
            [
                (entry["event"], entry["state"]["advance_invocation_count"])
                for entry in entries
                if entry["event"]
                in {"STRUCTURAL_STARTED", "DEVELOPMENT_STARTED"}
            ],
            [("STRUCTURAL_STARTED", 1), ("DEVELOPMENT_STARTED", 2)],
        )

    def test_each_counter_claim_is_durable_before_value_bearing_verification(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend()
        events: list[str] = []
        original_claim = state_module._PrivateStore.claim_advance
        original_verify = state_module._PrivateStore.verify_accepted_advance

        def claim(store, **kwargs):
            result = original_claim(store, **kwargs)
            events.append("claim")
            return result

        def verify(store):
            events.append("verify")
            return original_verify(store)

        with (
            mock.patch.object(
                state_module._PrivateStore, "claim_advance", new=claim
            ),
            mock.patch.object(
                state_module._PrivateStore,
                "verify_accepted_advance",
                new=verify,
            ),
        ):
            self.advance_to_structural_go(backend)
            self.engine(backend).advance()
        self.assertEqual(events, ["claim", "verify", "claim", "verify"])

    def test_crash_before_claim_ledger_append_leaves_zero_and_no_backend_access(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend()
        original = state_module._PrivateStore._append

        def crash_before_claim(store, event, state):
            if event == "STRUCTURAL_STARTED":
                raise SimulatedPowerLoss()
            return original(store, event, state)

        with mock.patch.object(
            state_module._PrivateStore,
            "_append",
            new=crash_before_claim,
        ):
            with self.assertRaises(SimulatedPowerLoss):
                self.engine(backend).advance()
        self.assertEqual(self.latest_state()["phase"], "INIT")
        self.assertEqual(self.latest_state()["advance_invocation_count"], 0)
        self.assertTrue(all(value == 0 for value in backend.calls.values()))
        retry = self.engine(backend).advance()
        self.assertEqual(retry.route, "GO_STRUCTURAL_PREFLIGHT")
        self.assertEqual(self.latest_state()["advance_invocation_count"], 1)

    def test_crash_after_claim_before_backend_is_nonreplayable_and_immutable(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend()
        with mock.patch.object(
            Gate1Engine,
            "_advance_structural",
            side_effect=SimulatedPowerLoss(),
        ):
            with self.assertRaises(SimulatedPowerLoss):
                self.engine(backend).advance()
        self.assertEqual(self.latest_state()["phase"], "STRUCTURAL_STARTED")
        self.assertEqual(self.latest_state()["advance_invocation_count"], 1)
        self.assertTrue(all(value == 0 for value in backend.calls.values()))
        custody_before = self.custody_snapshot()
        rejected = self.engine(backend).advance()
        self.assertEqual(rejected.code, "STATE_FAIL_CLOSED_NO_RERUN")
        self.assertEqual(self.custody_snapshot(), custody_before)
        self.assertTrue(all(value == 0 for value in backend.calls.values()))

    def test_forged_replayed_phase_cannot_bypass_count_two_cap(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        self.engine(backend).advance()
        ledger = self.root / ".gate1_runtime" / "ledger"
        last_sequence = len(tuple(ledger.glob("*.json")))

        def forge_latest_phase(sequence, body):
            if sequence == last_sequence:
                body["state"]["phase"] = "STRUCTURAL_GO"

        self.rewrite_ledger_chain(forge_latest_phase)
        self.assertEqual(self.latest_state()["phase"], "STRUCTURAL_GO")
        self.assertEqual(self.latest_state()["advance_invocation_count"], 2)
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        rejected = self.engine(backend).advance()
        self.assertEqual(rejected.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)

    def test_canonical_hash_chain_counter_rollback_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        ledger = self.root / ".gate1_runtime" / "ledger"
        last_sequence = len(tuple(ledger.glob("*.json")))

        def roll_back_latest_counter(sequence, body):
            if sequence == last_sequence:
                body["state"]["advance_invocation_count"] = 0

        self.rewrite_ledger_chain(roll_back_latest_counter)
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        rejected = self.engine(backend).advance()
        self.assertEqual(rejected.code, "PRIVATE_INVOCATION_COUNTER_INVALID")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)

    def test_structural_hold_rejects_second_advance_without_any_mutation_or_access(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend(
            structural_routes=("HOLD_STRUCTURAL_PREFLIGHT", "GO_STRUCTURAL_PREFLIGHT")
        )
        hold = self.engine(backend).advance()
        self.assertEqual(hold.route, "HOLD_STRUCTURAL_PREFLIGHT")
        self.assertEqual(self.latest_state()["advance_invocation_count"], 1)
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        with (
            mock.patch.object(state_module, "_inputs_tree_digest") as input_access,
            mock.patch.object(
                state_module._PrivateStore, "_verify_receipts"
            ) as artifact_access,
            mock.patch.object(
                state_module._PrivateStore, "_verify_outbox"
            ) as outbox_access,
        ):
            rejected = self.engine(backend).advance()
        self.assertEqual(rejected.code, "STATE_STRUCTURAL_HOLD_NO_RERUN")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)
        input_access.assert_not_called()
        artifact_access.assert_not_called()
        outbox_access.assert_not_called()
        self.assertEqual(len(self.latest_state()["returns"]), 1)

    def test_confirmatory_z_structural_failure_routes_contract_stop(self) -> None:
        backend = ScriptedSyntheticBackend(
            structural_routes=("STOP_STRUCTURAL_CONTRACT",)
        )
        result = self.engine(backend).advance()
        self.assertEqual(result.route, "STOP_STRUCTURAL_CONTRACT")
        self.assertTrue(result.terminal)
        self.assertEqual(backend.calls["DEVELOPMENT"], 0)
        self.assertEqual(self.latest_state()["advance_invocation_count"], 1)
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        rejected = self.engine(backend).advance()
        self.assertEqual(rejected.code, "STATE_TERMINAL_NO_RERUN")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)

    def test_structural_hold_remains_nonreplayable_after_input_correction(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend(
            structural_routes=("HOLD_STRUCTURAL_PREFLIGHT", "GO_STRUCTURAL_PREFLIGHT")
        )
        hold = self.engine(backend).advance()
        self.assertEqual(hold.route, "HOLD_STRUCTURAL_PREFLIGHT")
        (self.root / "INPUTS" / "partial_source.bin").write_bytes(
            b"corrected-six-source-set"
        )
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        rejected = self.engine(backend).advance()
        self.assertEqual(rejected.code, "STATE_STRUCTURAL_HOLD_NO_RERUN")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)
        state = self.latest_state()
        self.assertIsNone(state["source_manifest_sha256"])
        self.assertIsNone(state["inputs_tree_sha256"])
        self.assertEqual(state["advance_invocation_count"], 1)

    def test_input_mutation_after_structural_go_is_rejected_before_backend(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        (self.root / "INPUTS" / "partial_source.bin").write_bytes(b"post-go-drift")
        before = dict(backend.calls)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "INPUTS_DRIFT_AFTER_STRUCTURAL_GO")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.latest_state()["advance_invocation_count"], 2)
        state_outbox_before = self.custody_snapshot()
        with mock.patch.object(state_module, "_inputs_tree_digest") as input_access:
            replay = self.engine(backend).advance()
        self.assertEqual(replay.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        input_access.assert_not_called()
        self.assertEqual(self.custody_snapshot(), state_outbox_before)

    def test_backend_input_mutation_fails_closed(self) -> None:
        backend = ScriptedSyntheticBackend(mutate_inputs_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["SUPPORT"], 0)

    def test_stage_context_does_not_expose_package_root_or_package_hash(self) -> None:
        fields = set(StageContext.__dataclass_fields__)
        self.assertNotIn("package_root", fields)
        self.assertNotIn("package_sha256", fields)

    def test_unavailable_production_backend_holds_without_synthetic_data(self) -> None:
        result = Gate1Engine.for_production(
            self.root, UnavailableProductionBackend()
        ).advance()
        self.assertEqual(result.route, "HOLD_STRUCTURAL_PREFLIGHT")
        self.assertFalse(result.terminal)
        self.assertEqual(len(self.latest_state()["receipts"]), 1)

    def test_development_stop_never_starts_support(self) -> None:
        backend = ScriptedSyntheticBackend(development_route="STOP_CALIBRATION_NO_RULE")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.route, "STOP_CALIBRATION_NO_RULE")
        self.assertEqual(backend.calls["SUPPORT"], 0)
        self.assertEqual(backend.calls["CERTIFICATION"], 0)
        self.assertEqual(backend.calls["FINAL"], 0)

    def test_early_development_stop_has_no_outcome_claims(self) -> None:
        backend = ScriptedSyntheticBackend(
            development_route="STOP_NUMERICAL_ENVIRONMENT"
        )
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.route, "STOP_NUMERICAL_ENVIRONMENT")
        receipt = self.latest_state()["receipts"][-1]
        receipt_path = (
            self.root
            / ".gate1_runtime"
            / "receipts"
            / f"R{receipt['invocation']:06d}_{receipt['stage']}.json"
        )
        self.assertEqual(
            json.loads(receipt_path.read_text(encoding="ascii"))["accessed"], []
        )

    def test_support_stop_prevents_certification_access(self) -> None:
        backend = ScriptedSyntheticBackend(support_route="STOP")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.route, "STOP_PREOUTCOME_SUPPORT")
        self.assertEqual(backend.calls["CERTIFICATION"], 0)
        self.assertEqual(backend.calls["FINAL"], 0)

    def test_certification_failure_keeps_final_unopened(self) -> None:
        backend = ScriptedSyntheticBackend(certification_route="STOP_CERTIFICATION_FDP")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.route, "STOP_CERTIFICATION_FDP")
        self.assertEqual(backend.calls["FINAL"], 0)
        events = [
            json.loads(path.read_text(encoding="ascii"))["event"]
            for path in sorted((self.root / ".gate1_runtime" / "ledger").glob("*.json"))
        ]
        self.assertNotIn("FINAL_STARTED", events)

    def test_final_claim_is_durable_before_final_backend(self) -> None:
        backend = ScriptedSyntheticBackend(final_route="FINAL_FAIL_PRIMARY_GATE")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.route, "FINAL_FAIL_PRIMARY_GATE")
        self.assertEqual(backend.final_phase_seen, "FINAL_STARTED")
        events = [
            json.loads(path.read_text(encoding="ascii"))["event"]
            for path in sorted((self.root / ".gate1_runtime" / "ledger").glob("*.json"))
        ]
        self.assertLess(events.index("FINAL_STARTED"), events.index("FINAL_TERMINAL"))

    def test_forged_backend_capability_token_fails_closed(self) -> None:
        backend = ScriptedSyntheticBackend(forge_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        self.assertEqual(self.latest_state()["phase"], "FAIL_CLOSED")
        before = dict(backend.calls)
        replay = self.engine(backend).advance()
        self.assertEqual(replay.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        self.assertEqual(backend.calls, before)

    def test_support_bare_mapping_is_rejected_before_certification(self) -> None:
        backend = ScriptedSyntheticBackend(bare_mapping_stage="SUPPORT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "SUPPORT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["CERTIFICATION"], 0)
        self.assertEqual(backend.calls["FINAL"], 0)

    def test_equal_but_replaced_support_envelope_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend(replace_support_for_certification=True)
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "CERTIFICATION_EXECUTION_FAILED")
        self.assertEqual(backend.calls["FINAL"], 0)

    def test_equal_but_replaced_certification_envelope_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend(replace_certification_for_final=True)
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "FINAL_EXECUTION_FAILED")

    def test_rewrapped_projected_result_with_same_token_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend(forge_stage="SUPPORT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "SUPPORT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["CERTIFICATION"], 0)

    def test_stage_capability_rejects_zero_head_and_direct_grant_construction(
        self,
    ) -> None:
        digest = hashlib.sha256(b"valid").hexdigest()
        self.assert_runner_code(
            "STAGE_ACCESS_POLICY_INVALID",
            lambda: StageAccessCapability(
                "FINAL",
                1,
                digest,
                "0" * 64,
                _enrollment=state_module._SYNTHETIC_TEST_ENROLLMENT,
                _seal=state_module._STAGE_CAPABILITY_SEAL,
            ),
        )
        self.assert_runner_code(
            "STAGE_VALUE_GRANT_INVALID",
            lambda: StageValueGrant(
                stage="FINAL",
                invocation=1,
                package_sha256=digest,
                head_sha256=digest,
                partition="FINAL_LOCK",
                timepoint="M_72H_OUTCOME",
                frame_sha256=digest,
                source_sha256=digest,
                provenance="SYNTHETIC_TEST_ONLY",
                enrollment=None,
                lease=object(),
                token=object(),
            ),
        )

    def test_production_direct_claim_is_forbidden_for_every_stage_label(self) -> None:
        digest = hashlib.sha256(b"valid-production-binding").hexdigest()
        for stage in (
            "STRUCTURAL",
            "DEVELOPMENT",
            "SUPPORT",
            "CERTIFICATION",
            "FINAL",
        ):
            capability = StageAccessCapability(
                stage,
                1,
                digest,
                digest,
                _enrollment=state_module._PRODUCTION_ENROLLMENT,
                _seal=state_module._STAGE_CAPABILITY_SEAL,
            )
            for partition, timepoint in capability.allowed_access:
                with self.subTest(stage=stage, access=(partition, timepoint)):
                    self.assert_runner_code(
                        "STAGE_ACCESS_DIRECT_CLAIM_FORBIDDEN",
                        lambda partition=partition, timepoint=timepoint: (
                            capability.claim(partition, timepoint)
                        ),
                    )

    def test_direct_claim_production_backend_cannot_reach_a_return(self) -> None:
        result = Gate1Engine.for_production(
            self.root, DirectClaimProductionBackend()
        ).advance()
        self.assertEqual(result.code, "STRUCTURAL_EXECUTION_FAILED")
        self.assertFalse((self.root / "OUTBOX" / "RETURN_000001").exists())

    def test_production_nonvalue_marker_is_stage_policy_bound(self) -> None:
        digest = hashlib.sha256(b"production-global-marker").hexdigest()
        structural = StageAccessCapability(
            "STRUCTURAL",
            1,
            digest,
            digest,
            _enrollment=state_module._PRODUCTION_ENROLLMENT,
            _seal=state_module._STAGE_CAPABILITY_SEAL,
        )
        structural.mark_structural_nonvalue_access("GLOBAL", "SOURCE_WHOLE_FILE_HASH")
        structural.mark_nonvalue_access("GLOBAL", "GR_IDENTITY_METADATA")
        structural.mark_nonvalue_access("GLOBAL", "GCTX_REPRESENTATION_METADATA")
        self.assert_runner_code(
            "STAGE_ACCESS_FORBIDDEN",
            lambda: structural.mark_structural_nonvalue_access(
                "CERTIFICATION", "Z_24H_STRUCTURE"
            ),
        )
        self.assert_runner_code(
            "STAGE_ACCESS_FORBIDDEN",
            lambda: structural._claim_for_synthetic_test(
                "CERTIFICATION", "Z_24H_STRUCTURE"
            ),
        )
        development = StageAccessCapability(
            "DEVELOPMENT",
            2,
            digest,
            digest,
            _enrollment=state_module._PRODUCTION_ENROLLMENT,
            _seal=state_module._STAGE_CAPABILITY_SEAL,
        )
        for timepoint in (
            "SOURCE_WHOLE_FILE_HASH",
            "GR_IDENTITY_METADATA",
            "GCTX_REPRESENTATION_METADATA",
        ):
            development.mark_nonvalue_access("GLOBAL", timepoint)
        self.assert_runner_code(
            "STAGE_ACCESS_FORBIDDEN",
            lambda: development.mark_nonvalue_access(
                "GLOBAL", "SOURCE_WHOLE_FILE_HASH"
            ),
        )
        self.assert_runner_code(
            "STAGE_ACCESS_FORBIDDEN",
            lambda: development.mark_structural_nonvalue_access(
                "GLOBAL", "SOURCE_WHOLE_FILE_HASH"
            ),
        )

    def test_development_reconstitution_receipt_is_exact_three_globals(self) -> None:
        globals_only = {
            ("GLOBAL", "SOURCE_WHOLE_FILE_HASH"),
            ("GLOBAL", "GR_IDENTITY_METADATA"),
            ("GLOBAL", "GCTX_REPRESENTATION_METADATA"),
        }

        def receipt(accessed):
            return {
                "accessed": [
                    {"partition": partition, "timepoint": timepoint}
                    for partition, timepoint in sorted(accessed)
                ]
            }

        state_module._require_access(
            "DEVELOPMENT", receipt(globals_only), "RECONSTITUTION"
        )
        with self.assertRaises(SafeRunnerError):
            state_module._require_access(
                "DEVELOPMENT",
                receipt(globals_only - {("GLOBAL", "GR_IDENTITY_METADATA")}),
                "RECONSTITUTION",
            )
        with self.assertRaises(SafeRunnerError):
            state_module._require_access(
                "DEVELOPMENT",
                receipt(globals_only | {("LEARN", "X_3H_OUTCOME")}),
                "RECONSTITUTION",
            )
        self.assertEqual(len(state_module._ACCESS_POLICY["STRUCTURAL"]), 11)
        self.assertEqual(len(state_module._ACCESS_POLICY["DEVELOPMENT"]), 9)

    def test_sealing_already_read_only_artifact_preserves_file_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "artifact"
            artifact.mkdir(mode=0o700)
            value = artifact / "private.gctx"
            value.write_bytes(b"sealed-identity")
            os.chmod(value, 0o400)
            before = value.stat()
            state_module._seal_artifact_tree(artifact)
            after = value.stat()
            self.assertEqual(before.st_ctime_ns, after.st_ctime_ns)
            self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
            os.chmod(artifact, 0o700)
            os.chmod(value, 0o600)

    def test_missing_required_stage_access_fails_closed(self) -> None:
        backend = ScriptedSyntheticBackend(omit_access_stage="SUPPORT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "SUPPORT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["CERTIFICATION"], 0)

    def test_forbidden_partition_timepoint_access_is_blocked(self) -> None:
        backend = ScriptedSyntheticBackend(forbidden_access_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["SUPPORT"], 0)

    def test_development_exception_after_claim_is_not_replayable(self) -> None:
        backend = ScriptedSyntheticBackend(error_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        self.assertEqual(self.latest_state()["phase"], "FAIL_CLOSED")
        self.assertIsNotNone(backend.failed_capability)
        self.assertFalse(backend.failed_capability._lease.active)
        self.assertTrue(backend.failed_capability._sealed)
        before = dict(backend.calls)
        replay = self.engine(backend).advance()
        self.assertEqual(replay.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        self.assertEqual(backend.calls, before)

    def test_package_content_drift_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        (self.root / "IMMUTABLE_PACKAGE_FILE.txt").write_text(
            "changed\n", encoding="ascii"
        )
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PACKAGE_DRIFT")
        self.assertEqual(backend.calls["DEVELOPMENT"], 0)

    def test_package_permission_drift_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        os.chmod(self.root / "IMMUTABLE_PACKAGE_FILE.txt", 0o600)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PACKAGE_DRIFT")

    def test_package_symlink_is_rejected_before_initialization(self) -> None:
        (self.root / "LINKED_PACKAGE_FILE").symlink_to(
            self.root / "IMMUTABLE_PACKAGE_FILE.txt"
        )
        result = self.engine(ScriptedSyntheticBackend()).advance()
        self.assertEqual(result.code, "PACKAGE_SYMLINK_FORBIDDEN")
        self.assertFalse((self.root / ".gate1_runtime").exists())

    def test_runtime_permission_tamper_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        os.chmod(self.root / ".gate1_runtime", 0o755)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PRIVATE_STATE_PERMISSION_INVALID")

    def test_deleted_invocation_claim_ledger_entry_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        ledger = self.root / ".gate1_runtime" / "ledger"
        claim = next(
            path
            for path in sorted(ledger.glob("*.json"))
            if json.loads(path.read_text(encoding="ascii"))["event"]
            == "STRUCTURAL_STARTED"
        )
        claim.unlink()
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PRIVATE_LEDGER_SEQUENCE_INVALID")

    def test_head_sequence_skip_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        head_path = self.root / ".gate1_runtime" / "HEAD.json"
        head = json.loads(head_path.read_text(encoding="ascii"))
        head["sequence"] += 1
        head_path.write_text(
            json.dumps(head, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            + "\n",
            encoding="ascii",
        )
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PRIVATE_LEDGER_SEQUENCE_INVALID")

    def test_v4_private_head_protocol_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        head_path = self.root / ".gate1_runtime" / "HEAD.json"
        head = json.loads(head_path.read_text(encoding="ascii"))
        head["runner_protocol_id"] = (
            "LINCS_LJP_GATE1_SEALED_RUNNER_V4_20260821"
        )
        head_path.write_text(
            json.dumps(
                head,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
            + "\n",
            encoding="ascii",
        )
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PRIVATE_HEAD_INVALID")

    def test_overwritten_ledger_entry_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        ledger = self.root / ".gate1_runtime" / "ledger"
        target = sorted(ledger.glob("*.json"))[0]
        os.chmod(target, 0o600)
        target.write_bytes(target.read_bytes() + b" ")
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PRIVATE_STATE_PERMISSION_INVALID")

    def test_backend_package_mutation_stops_before_later_partition_access(self) -> None:
        backend = ScriptedSyntheticBackend(mutate_package_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["SUPPORT"], 0)
        self.assertEqual(backend.calls["CERTIFICATION"], 0)

    def test_prior_artifact_tamper_during_backend_call_fails_closed(self) -> None:
        backend = ScriptedSyntheticBackend(mutate_prior_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        self.assertEqual(backend.calls["SUPPORT"], 0)

    def _assert_outbox_attack_is_quarantined(self, attack: str) -> None:
        backend = ScriptedSyntheticBackend(outbox_attack=attack)
        self.advance_to_structural_go(backend)
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "DEVELOPMENT_EXECUTION_FAILED")
        outbox = self.root / "OUTBOX"
        self.assertEqual({path.name for path in outbox.iterdir()}, {"RETURN_000001"})
        for path in outbox.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"PRIVATE_OUTBOX_SECRET", path.read_bytes())

    def test_backend_outbox_root_secret_is_quarantined(self) -> None:
        self._assert_outbox_attack_is_quarantined("root_secret")

    def test_backend_old_return_modification_is_quarantined(self) -> None:
        self._assert_outbox_attack_is_quarantined("modify_old_return")

    def test_backend_old_return_extra_file_is_quarantined(self) -> None:
        self._assert_outbox_attack_is_quarantined("add_old_return_file")

    def test_backend_stdout_and_stderr_never_reach_caller_or_outbox(self) -> None:
        backend = ScriptedSyntheticBackend(print_stage="DEVELOPMENT")
        self.advance_to_structural_go(backend)
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = self.engine(backend).advance()
        self.assertEqual(result.code, "PASS")
        self.assertNotIn("PRIVATE_BACKEND", stdout.getvalue())
        self.assertNotIn("PRIVATE_BACKEND", stderr.getvalue())
        for path in (self.root / "OUTBOX").rglob("*"):
            if path.is_file():
                self.assertNotIn(b"PRIVATE_BACKEND", path.read_bytes())

    def test_outbox_overwrite_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        target = self.publication(1) / "RETURN" / "RETURN_STATUS.json"
        target.write_bytes(target.read_bytes() + b" ")
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "OUTBOX_ARCHIVE_INVALID")

    def test_outbox_symlink_is_rejected(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        return_dir = self.publication(1) / "RETURN"
        target = return_dir / "RETURN_STATUS.json"
        target.unlink()
        target.symlink_to(return_dir / "SAFE_AGGREGATES.json")
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "PRIVATE_STATE_FILE_INVALID")

    def test_outbox_file_set_is_fixed(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        publication = self.publication(1)
        self.assertEqual(
            {path.name for path in publication.iterdir()},
            {
                "RETURN",
                "LINCS_LJP_GATE1_SAFE_RETURN.zip",
                "LINCS_LJP_GATE1_SAFE_RETURN.zip.sha256",
            },
        )
        self.assertEqual(
            {path.name for path in (publication / "RETURN").iterdir()},
            set(PACKABLE_FILES),
        )
        (publication / "EXTRA.txt").write_text("forbidden\n", encoding="ascii")
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "OUTBOX_PUBLICATION_SET_INVALID")

    def test_cert_started_power_loss_never_replays_cert_or_final(self) -> None:
        backend = ScriptedSyntheticBackend(crash_stage="CERTIFICATION")
        self.advance_to_structural_go(backend)
        with self.assertRaises(SimulatedPowerLoss):
            self.engine(backend).advance()
        self.assertEqual(self.latest_state()["phase"], "CERT_STARTED")
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        self.assertEqual(backend.calls, before)
        self.assertEqual(backend.calls["FINAL"], 0)
        self.assertEqual(self.custody_snapshot(), custody_before)

    def test_structural_power_loss_is_not_implicitly_relabelled_hold_or_replayed(
        self,
    ) -> None:
        backend = ScriptedSyntheticBackend(crash_stage="STRUCTURAL")
        with self.assertRaises(SimulatedPowerLoss):
            self.engine(backend).advance()
        self.assertEqual(self.latest_state()["phase"], "STRUCTURAL_STARTED")
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "STATE_FAIL_CLOSED_NO_RERUN")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.latest_state()["phase"], "STRUCTURAL_STARTED")
        self.assertEqual(self.custody_snapshot(), custody_before)

    def test_final_started_power_loss_never_replays_final(self) -> None:
        backend = ScriptedSyntheticBackend(crash_stage="FINAL")
        self.advance_to_structural_go(backend)
        with self.assertRaises(SimulatedPowerLoss):
            self.engine(backend).advance()
        self.assertEqual(self.latest_state()["phase"], "FINAL_STARTED")
        before = dict(backend.calls)
        custody_before = self.custody_snapshot()
        result = self.engine(backend).advance()
        self.assertEqual(result.code, "ADVANCE_INVOCATION_LIMIT_REACHED")
        self.assertEqual(backend.calls, before)
        self.assertEqual(self.custody_snapshot(), custody_before)

    def test_final_archive_sidecar_and_modes_are_fixed(self) -> None:
        backend = ScriptedSyntheticBackend()
        self.advance_to_structural_go(backend)
        self.engine(backend).advance()
        publication = self.publication(2)
        for path in publication.rglob("*"):
            mode = stat.S_IMODE(path.lstat().st_mode)
            self.assertEqual(mode, 0o755 if path.is_dir() else 0o644)
        archive = publication / "LINCS_LJP_GATE1_SAFE_RETURN.zip"
        sidecar = publication / "LINCS_LJP_GATE1_SAFE_RETURN.zip.sha256"
        self.assertTrue(
            sidecar.read_text(encoding="ascii").endswith(f"  {archive.name}\n")
        )
        self.assertEqual(
            validate_archive(archive).route,
            "FINAL_PASS_COMPLETE_CASE_ONLY",
        )

    def test_cli_rejects_stage_seed_force_and_rerun_arguments(self) -> None:
        script = Path(__file__).resolve().parents[1] / "run_gate1.py"
        build_root = script.parents[1]
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONPATH"] = os.pathsep.join(
            (
                str(build_root),
                str(build_root / "EXECUTION"),
                str(build_root / "RETURN_CONTRACT"),
            )
        )
        for arguments in (
            ("advance", "--stage", "FINAL"),
            ("advance", "--seed", "1"),
            ("advance", "--force"),
            ("advance", "--rerun"),
        ):
            with self.subTest(arguments=arguments):
                completed = subprocess.run(
                    (sys.executable, "-B", str(script), *arguments),
                    check=False,
                    capture_output=True,
                    env=environment,
                    text=True,
                )
                self.assertEqual(completed.returncode, 2)
                self.assertEqual(completed.stderr, "")
                self.assertEqual(
                    json.loads(completed.stdout)["code"], "SEALED_RUNNER_FAIL_CLOSED"
                )

    def test_entrypoint_import_is_clean_before_runtime_static_preflight(self) -> None:
        build_root = Path(__file__).resolve().parents[2]
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONPATH"] = os.pathsep.join(
            (
                str(build_root),
                str(build_root / "EXECUTION"),
                str(build_root / "RETURN_CONTRACT"),
            )
        )
        program = "\n".join(
            (
                "import json, sys",
                "import EXECUTION.run_gate1",
                "blocked = sorted(name for name in ('EXECUTION.state_machine', 'RETURN_CONTRACT.safe_return_contract') if name in sys.modules)",
                "print(json.dumps(blocked))",
            )
        )
        completed = subprocess.run(
            (sys.executable, "-B", "-c", program),
            check=False,
            capture_output=True,
            env=environment,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [])

    def test_entrypoint_runtime_preflight_precedes_state_and_backend_both_times(
        self,
    ) -> None:
        events: list[str] = []
        package_root = Path(runner_module.__file__).resolve().parents[1]
        bootstrap = package_root / "EXECUTION/numerical_bootstrap.py"

        class Result:
            exit_code = 0

            @staticmethod
            def as_dict():
                return runner_module._generic_failure().as_dict()

        class Engine:
            @classmethod
            def for_production(cls, package_root, backend):
                del package_root, backend
                events.append("engine")
                return cls()

            def advance(self):
                events.append("advance")
                return Result()

        class StateModule:
            BACKEND_PROTOCOL_ID = runner_module.BACKEND_PROTOCOL_ID
            Gate1Engine = Engine

        def preflight(execution_dir, package_root):
            del execution_dir, package_root
            events.append("static")
            return "a" * 64

        def numerical_preflight(package_root, bootstrap):
            del package_root, bootstrap
            self.assertEqual(events[-1], "static")
            events.append("numerical")

        def load_state():
            self.assertEqual(events[-1], "numerical")
            events.append("state")
            return StateModule

        def load_backend(package_root, state_module):
            del package_root
            self.assertIs(state_module, StateModule)
            self.assertEqual(events[-1], "state")
            events.append("backend")
            return object()

        with (
            mock.patch.object(
                runner_module, "_runtime_static_preflight", side_effect=preflight
            ),
            mock.patch.object(
                runner_module, "_invoke_preflight", side_effect=numerical_preflight
            ),
            mock.patch.object(runner_module, "_assert_runner_preimport_clean"),
            mock.patch.object(
                runner_module, "_load_state_module", side_effect=load_state
            ),
            mock.patch.object(
                runner_module, "load_production_backend", side_effect=load_backend
            ),
            mock.patch.object(runner_module.os, "write", return_value=1),
        ):
            self.assertEqual(
                runner_module._isolated_main(
                    ("advance",), package_root, bootstrap
                ),
                0,
            )
            self.assertEqual(
                runner_module._isolated_main(
                    ("advance",), package_root, bootstrap
                ),
                0,
            )
        self.assertEqual(
            events,
            [
                "static",
                "numerical",
                "state",
                "backend",
                "engine",
                "advance",
                "static",
                "numerical",
                "state",
                "backend",
                "engine",
                "advance",
            ],
        )

    def test_entrypoint_recheck_blocks_pre_first_and_between_call_tamper(self) -> None:
        package_root = Path(runner_module.__file__).resolve().parents[1]
        bootstrap = package_root / "EXECUTION/numerical_bootstrap.py"
        for side_effect, expected_state_calls in (
            ([RuntimeError("tampered-before-first")], 0),
            (["b" * 64, RuntimeError("tampered-between-calls")], 1),
        ):
            with self.subTest(expected_state_calls=expected_state_calls):
                state = mock.Mock()
                state.BACKEND_PROTOCOL_ID = runner_module.BACKEND_PROTOCOL_ID
                engine = mock.Mock()
                engine.advance.return_value = runner_module._PublicResult(
                    result="RETURN_READY",
                    code="PASS",
                    stage="STRUCTURAL",
                    route="GO_STRUCTURAL_PREFLIGHT",
                    terminal=False,
                    return_index=1,
                    exit_code=0,
                )
                state.Gate1Engine.for_production.return_value = engine
                writes: list[bytes] = []

                def capture(_descriptor, payload):
                    writes.append(payload)
                    return len(payload)

                with (
                    mock.patch.object(
                        runner_module,
                        "_runtime_static_preflight",
                        side_effect=side_effect,
                    ),
                    mock.patch.object(runner_module, "_invoke_preflight"),
                    mock.patch.object(
                        runner_module, "_assert_runner_preimport_clean"
                    ),
                    mock.patch.object(
                        runner_module, "_load_state_module", return_value=state
                    ) as load_state,
                    mock.patch.object(
                        runner_module,
                        "load_production_backend",
                        return_value=object(),
                    ),
                    mock.patch.object(runner_module.os, "write", side_effect=capture),
                ):
                    first = runner_module._isolated_main(
                        ("advance",), package_root, bootstrap
                    )
                    second = (
                        runner_module._isolated_main(
                            ("advance",), package_root, bootstrap
                        )
                        if len(side_effect) == 2
                        else None
                    )
                if expected_state_calls == 0:
                    self.assertEqual(first, 2)
                else:
                    self.assertEqual(first, 0)
                    self.assertEqual(second, 2)
                self.assertEqual(load_state.call_count, expected_state_calls)
                self.assertEqual(engine.advance.call_count, expected_state_calls)
                self.assertEqual(len(writes), len(side_effect))
                self.assertEqual(
                    json.loads(writes[-1])["code"],
                    "SEALED_RUNNER_FAIL_CLOSED",
                )

    def test_fixed_backend_factory_receives_no_package_root_argument(self) -> None:
        execution = self.root / "EXECUTION"
        execution.mkdir()
        (execution / "production_backend.py").write_text(
            "\n".join(
                (
                    "class Backend:",
                    f"    backend_protocol_id = {BACKEND_PROTOCOL_ID!r}",
                    "    backend_mode = 'PRODUCTION'",
                    "def create_backend():",
                    "    return Backend()",
                    "",
                )
            ),
            encoding="ascii",
        )
        backend = _FixedProductionBackendLoader(self.root)._load()
        self.assertEqual(backend.backend_mode, "PRODUCTION")


if __name__ == "__main__":
    unittest.main()
