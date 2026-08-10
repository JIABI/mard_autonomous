"""Runner tests: modes route correctly, gate-check-only creates NO development output, lock-validation blocked."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUNNER = ROOT / "run_opal_frontier_g3_d5.sh"
DEV_DIR = ROOT / "outputs" / "opal_frontier_g3_d5_development_v3"


def _run(*args):
    return subprocess.run(["bash", str(RUNNER), *args], cwd=str(ROOT), capture_output=True, text=True, timeout=600)


class RunnerTests(unittest.TestCase):
    def test_usage_on_bad_mode(self):
        r = _run("--nonsense")
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage", r.stdout + r.stderr)

    def test_dev_gate_check_only_creates_no_output(self):
        existed = DEV_DIR.exists()
        r = _run("--development", "--gate-check-only")
        self.assertFalse(DEV_DIR.exists() and not existed, "gate-check-only must not create development output")
        self.assertIn("development_output_created", r.stdout)

    def test_lock_validation_blocked(self):
        r = _run("--lock-validation", "--gate-check-only")
        self.assertIn("LOCK_VALIDATION_BLOCKED", r.stdout)

    def test_validate_only_requires_dir(self):
        r = _run("--validate-only")
        self.assertEqual(r.returncode, 2)

    def test_runner_does_not_pass_extra_args_to_generator(self):
        # --validate-only routes the second arg as the directory, not to the generator
        r = _run("--validate-only", "outputs/opal_frontier_g3_d5_smoke_v3")
        self.assertIn("status", r.stdout)


if __name__ == "__main__":
    unittest.main()
