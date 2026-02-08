#!/usr/bin/env python3
"""
Training script for ResTranOCR (best performing configuration).

This script has been simplified to only run the best performing configuration:
ResTranOCR with STN, which achieved 77.90% validation accuracy in ablation studies.

The original ablation study tested 4 configurations:
- crnn_no_stn: 74.45%
- crnn_with_stn: 75.65%
- restran34_no_stn: 75.80%
- restran34_with_stn: 77.90% ← BEST (kept in codebase)
"""

import os
import subprocess
import sys


def main() -> None:
    """Run training with the best performing configuration."""
    experiments_dir = "experiments"
    os.makedirs(experiments_dir, exist_ok=True)

    experiment_name = "restran34_with_stn"
    log_path = os.path.join(experiments_dir, f"{experiment_name}.log")

    # Build command for best configuration
    cmd = [
        sys.executable or "python3", "train.py",
        "-n", experiment_name,
        "--aug-level", "full",
        "--output-dir", experiments_dir
    ]

    print(f"🚀 Running training with best configuration: ResTranOCR + STN")
    print(f"   (77.90% val accuracy in ablation studies)")
    print(f"\nCommand: {' '.join(cmd)}")
    print(f"Log file: {log_path}\n")

    try:
        with open(log_path, "w") as log_file:
            process = subprocess.run(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=os.path.dirname(os.path.abspath(__file__)),
            )

        if process.returncode != 0:
            print(f"❌ Training FAILED with return code {process.returncode}")
            print(f"   See log: {log_path}")
            sys.exit(1)

        print(f"✅ Training COMPLETED successfully!")
        print(f"   Log: {log_path}")
        print(f"   Checkpoint: {experiments_dir}/{experiment_name}_best.pth")
        print(f"   Submission: {experiments_dir}/submission_{experiment_name}.txt")

    except Exception as e:
        print(f"❌ ERROR while running training: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()