"""
run_pipeline.py

Master orchestrator for the full PRECOG NLP pipeline.
Run this after generation is complete to produce all outputs.

Steps:
  1. build_dataset.py  — consolidate JSONL cache into final_dataset.csv
  2. stylometry.py     — Task 1: feature extraction + all figures
  3. classifiers.py    — Task 2: Tier A + Tier B + Tier C
  4. explainability.py — Task 3: SHAP + Captum
  5. adversarial.py    — Task 4: GA attack on Tier A

Usage:
  python run_pipeline.py              # run all steps
  python run_pipeline.py --from 3     # start from step 3
  python run_pipeline.py --only 1,2   # run only steps 1 and 2
"""

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent


def run(script: str, args: list[str] = None) -> int:
    cmd = [sys.executable, str(SRC / script)] + (args or [])
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd)
    return result.returncode


STEPS = {
    1: ("build_dataset.py",  [],              "Consolidate dataset"),
    2: ("stylometry.py",     [],              "Task 1: Stylometric analysis"),
    3: ("classifiers.py",    ["--tier", "A"], "Task 2 Tier A: XGBoost"),
    4: ("classifiers.py",    ["--tier", "B"], "Task 2 Tier B: FNN + FastText"),
    5: ("classifiers.py",    ["--tier", "C"], "Task 2 Tier C: RoBERTa + LoRA"),
    6: ("explainability.py", ["--tier", "A"], "Task 3: SHAP on Tier A"),
    7: ("explainability.py", ["--tier", "C"], "Task 3: SHAP + IG on Tier C"),
    8: ("adversarial.py",    ["--mode", "llm", "--n", "20"], "Task 4: LLM-mutator GA"),
    9: ("adversarial.py",    ["--mode", "syn", "--n", "30"], "Task 4: Synonym GA (baseline)"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from",  dest="from_step", type=int, default=1)
    parser.add_argument("--only",  dest="only",      type=str, default=None,
                        help="Comma-separated step numbers, e.g. '1,2'")
    args = parser.parse_args()

    if args.only:
        steps_to_run = [int(x) for x in args.only.split(",")]
    else:
        steps_to_run = [s for s in STEPS if s >= args.from_step]

    print(f"Pipeline steps to run: {steps_to_run}")
    failed = []
    for step_num in steps_to_run:
        script, extra_args, label = STEPS[step_num]
        print(f"\n[Step {step_num}] {label}")
        rc = run(script, extra_args)
        if rc != 0:
            print(f"  Step {step_num} FAILED (exit {rc}) — continuing")
            failed.append((step_num, label))

    print(f"\n{'='*60}")
    if failed:
        print(f"Pipeline done with {len(failed)} failure(s):")
        for n, lbl in failed:
            print(f"  Step {n}: {lbl}")
    else:
        print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
