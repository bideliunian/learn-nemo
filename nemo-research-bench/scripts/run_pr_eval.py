"""CI regression eval — runs the first 5 benchmark questions.

Used by `make bench-pr` to catch regressions on every PR without the cost
of the full 20-question suite.
"""

import subprocess
import sys

if __name__ == "__main__":
    result = subprocess.run(
        [sys.executable, "scripts/run_benchmark.py", "--limit", "5"],
        check=False,
    )
    sys.exit(result.returncode)
