from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from gate1model.validate_sign import SignValidationError, validate_sign


class SignManifestTests(unittest.TestCase):
    def test_sign_manifest_is_canonical_complete_and_fail_closed(self) -> None:
        root = Path(__file__).resolve().parents[1]
        result = validate_sign(root)
        self.assertTrue(result["valid"])
        self.assertFalse(result["outcome_access_authorized"])
        self.assertRegex(str(result["module_manifest_sha256"]), r"^[0-9a-f]{64}$")

    def test_sign_rejects_stale_governance_binding(self) -> None:
        root = Path(__file__).resolve().parents[1]
        sign = json.loads((root / "SIGN.json").read_text(encoding="utf-8"))
        sign["bindings"]["governance_execution_amendment_sha256"] = "0" * 64
        with mock.patch("gate1model.validate_sign._strict_json", return_value=sign):
            with self.assertRaises(SignValidationError) as context:
                validate_sign(root)
        self.assertEqual(str(context.exception), "SIGN_BINDINGS_MISMATCH")

    def test_sign_rejects_authorization_status_and_review_drift(self) -> None:
        root = Path(__file__).resolve().parents[1]
        baseline = json.loads((root / "SIGN.json").read_text(encoding="utf-8"))
        variants = []
        for key in baseline["authorization"]:
            changed = json.loads(json.dumps(baseline))
            changed["authorization"][key] = not baseline["authorization"][key]
            variants.append(changed)
        for key, value in (
            ("status", "SIGN"),
            ("protocol_id", "OTHER"),
            ("schema_version", "1.0"),
        ):
            changed = json.loads(json.dumps(baseline))
            changed[key] = value
            variants.append(changed)
        changed = json.loads(json.dumps(baseline))
        changed["review"]["open_module_p0"] = 1
        variants.append(changed)
        for index, sign in enumerate(variants):
            with self.subTest(index=index):
                with mock.patch(
                    "gate1model.validate_sign._strict_json", return_value=sign
                ):
                    with self.assertRaises(SignValidationError):
                        validate_sign(root)


if __name__ == "__main__":
    unittest.main()
