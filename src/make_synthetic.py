"""Generate synthetic seed files.

    python src/make_synthetic.py --seeds 0-19 --rule linear

Writes data/synthetic/<rule>/seed_XXX.npz and manifest.json. Output is deterministic in the
seed, so files can be regenerated instead of committed.
"""

import argparse
import json

import data
import synthetic


def parse_seeds(spec):
    seeds = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-19", help="e.g. 0-19 or 0,3,5-7")
    ap.add_argument("--rule", default="linear", choices=sorted(synthetic.RULES))
    args = ap.parse_args()

    cal_path = data.calibration_path()
    if not cal_path.exists():
        data.save_calibration(data.calibrate(), cal_path)
    cal = data.load_calibration(cal_path)

    seeds = parse_seeds(args.seeds)
    for seed in seeds:
        path = synthetic.save_seed(synthetic.generate_seed(seed, cal, args.rule), cal_path)
        print(f"wrote {path}")

    manifest = {
        "rule": args.rule, "seeds": seeds,
        "n_features": synthetic.N_FEATURES, "t_train_max": synthetic.T_TRAIN_MAX,
        "t_test": synthetic.T_TEST, "val_frac": synthetic.VAL_FRAC,
        "calibration_file": cal_path.name, "git_commit": synthetic._git_commit(),
    }
    out = synthetic.SYNTHETIC_DIR / args.rule / "manifest.json"
    out.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
