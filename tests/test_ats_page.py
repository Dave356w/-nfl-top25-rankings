"""Run the spread pricing page's script with Node's built-in test runner."""

import shutil
import subprocess
import unittest
from pathlib import Path

NODE = shutil.which("node")


@unittest.skipIf(NODE is None, "Node is required for the spread pricing page tests")
class SpreadPricingPageTests(unittest.TestCase):
    def test_page_script(self):
        result = subprocess.run(
            [NODE, "--test", str(Path(__file__).with_name("ats_page.test.js"))],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
