"""Run the full thesis pipeline using online data only.

Default command:
    python run_pipeline.py

This downloads all required inputs from online sources, builds features, trains the
models, runs the 2026 World Cup simulation, and generates figures. No manual CSV file
is required by the default workflow.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-templates-only", action="store_true", help="Write blank templates and stop.")
    parser.add_argument("--skip-kaggle", action="store_true", help="Skip the online Kaggle current player-statistics source.")
    parser.add_argument("--skip-statsbomb", action="store_true", help="Skip StatsBomb Open Data historical player snapshots.")
    parser.add_argument("--require-kaggle", action="store_true", help="Stop if Kaggle download fails.")
    parser.add_argument("--kaggle-dataset", default="hubertsidorowicz/football-players-stats-2025-2026")
    parser.add_argument("--kaggle-file", default=None)
    parser.add_argument("--snapshot-date", default=None, help="Current player-statistics snapshot date. Defaults to today in UTC.")
    parser.add_argument("--keep-existing", action="store_true", help="Keep existing raw online files instead of replacing them.")
    parser.add_argument("--skip-simulation", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--simulations", type=int, default=1000)
    args = parser.parse_args()

    for d in ["data/raw", "data/templates", "data/processed", "data/config", "models", "output", "data/external"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "src/01_data_collection.py"]
    if args.make_templates_only:
        cmd.append("--make-templates-only")
    else:
        cmd += ["--auto-online", "--strict"]
    if args.skip_kaggle:
        cmd.append("--skip-kaggle")
    if args.skip_statsbomb:
        cmd.append("--skip-statsbomb")
    if args.require_kaggle:
        cmd.append("--require-kaggle")
    if args.keep_existing:
        cmd.append("--keep-existing")
    cmd += ["--kaggle-dataset", args.kaggle_dataset]
    if args.kaggle_file:
        cmd += ["--kaggle-file", args.kaggle_file]
    if args.snapshot_date:
        cmd += ["--snapshot-date", args.snapshot_date]
    run(cmd)

    if args.make_templates_only:
        print("\nTemplates created. The normal pipeline does not require manual CSV files.")
        return

    run([sys.executable, "src/02_preprocessing.py"])
    run([sys.executable, "src/03_model_training.py"])
    if not args.skip_simulation:
        run([sys.executable, "src/04_tournament_simulation.py", "--n", str(args.simulations)])
    if not args.skip_figures:
        run([sys.executable, "src/05_visualization.py"])
    print("\nPipeline finished. Use output/ and data/processed/ for thesis tables and figures.")


if __name__ == "__main__":
    main()
