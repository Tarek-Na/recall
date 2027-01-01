"""Run each project's tests in its own import context. No network or hardware."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="run a focused set of checks")
    parser.add_argument("--speech", action="store_true", help="also run the Windows synthetic voice demo")
    args = parser.parse_args()
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2")
    env.pop("PYTHONPATH", None)
    batches = {
        ".": ["test_recall_demo.py", "test_evaluate_guidance.py"],
        "Project-Alzheimer-assistant": ["tests/test_assistant.py", "tests/test_dialogue.py", "tests/test_intent.py"],
        "Project-Alzheimer-rover": ["tests"],
        "Project-Alzheimer": ["tests/test_acceptance_geometry.py", "tests/test_visual_evidence.py",
                              "tests/test_storage.py"],
    }
    for folder, paths in batches.items():
        print(f"Checking {folder}", flush=True)
        if not args.quick and folder != ".":
            paths = ["tests"]
        subprocess.run([sys.executable, "-m", "pytest", "--tb=short", *paths],
                       cwd=ROOT/folder, env=env, check=True)
    if args.speech:
        subprocess.run([sys.executable, "speech_demo.py"], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
