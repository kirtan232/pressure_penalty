"""Run the whole Pressure Penalty pipeline: extract -> features -> EDA -> baseline models.

Real data (Colab or a laptop with ~10 GB free RAM):
    python run_pipeline.py --source https://database.lichess.org/standard/lichess_db_standard_rated_2026-08.pgn.zst \
                           --out data --target-games 150000

Quick self-test on synthetic games (no internet needed, ~3 minutes):
    python run_pipeline.py --synthetic --out data_synthetic

Skip steps that already finished with --skip extract (or features, eda, models).
"""
import argparse
import os
import time

from pp import eda, extract, features, models, synth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="Lichess .pgn.zst URL or local file")
    ap.add_argument("--synthetic", action="store_true", help="generate and use a synthetic test file")
    ap.add_argument("--out", default="data")
    ap.add_argument("--target-games", type=int, default=150_000)
    ap.add_argument("--max-scan", type=int, default=20_000_000)
    ap.add_argument("--skip", nargs="*", default=[], choices=["extract", "features", "eda", "models"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    if "extract" not in a.skip:
        src = a.source
        if a.synthetic:
            src = os.path.join(a.out, "synthetic_sample.pgn.zst")
            if not os.path.exists(src):
                print("Generating synthetic games (test data only) ...")
                synth.generate(src, n_games=16000)
            a.target_games = min(a.target_games, 8000)
        if not src:
            ap.error("give --source or --synthetic")
        print(f"[1/4] Extracting games from {src}")
        extract.run(src, a.out, a.target_games, a.max_scan)
    if "features" not in a.skip:
        print("[2/4] Building windows and pressure pairs")
        features.build(a.out)
    if "eda" not in a.skip:
        print("[3/4] Exploratory data analysis")
        eda.run(a.out)
    if "models" not in a.skip:
        print("[4/4] Baseline models")
        models.run(a.out)
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. Outputs in {a.out}/: "
          "eda_summary.md, results_summary.md, figures/")


if __name__ == "__main__":
    main()
