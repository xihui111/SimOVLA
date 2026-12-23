"""Run the portable scheduler checks in isolation from the training stack."""
from pathlib import Path
import subprocess
import sys
import unittest


class TestAdaptiveEvidence(unittest.TestCase):
    def check_script(self, name):
        script = Path(__file__).resolve().parents[1] / "adaptive" / name
        subprocess.run([sys.executable, "-B", str(script)], check=True, timeout=90)

    def test_execution_rules(self):
        self.check_script("test_schedule.py")

    def test_matched_evidence(self):
        self.check_script("verify.py")


if __name__ == "__main__":
    unittest.main()
