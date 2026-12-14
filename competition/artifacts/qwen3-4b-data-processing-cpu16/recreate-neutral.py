"""Rebuild the measured CPU commit from the current checkout's Git objects."""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    reconstruct = Path(__file__).resolve().parents[2] / "recreate-neutral.py"
    result = subprocess.run([sys.executable, "-B", str(reconstruct), "cpu", "--source", "HEAD"], check=False)
    raise SystemExit(result.returncode)
