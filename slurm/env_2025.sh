# sourced by the test2025 jobs: conda environment, offline model cache
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV:-fm}"
export PYTHONNOUSERSITE=1 HF_HOME="$HOME/hf_cache" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# tasks that failed with an error (not a divergence) are recorded by grid_sweep.py and would
# be skipped on resubmission: drop those lines so they run again
retry_errors() {
  python - "$1" <<'PY'
import json, sys
from pathlib import Path
for p in Path("results", json.load(open(sys.argv[1]))["name"]).glob("*.jsonl"):
    lines = [l for l in p.read_text().splitlines() if l]
    keep = [l for l in lines if json.loads(l).get("status") != "error"]
    if len(keep) < len(lines):
        print(f"{p}: retrying {len(lines) - len(keep)} failed task(s)")
        p.write_text("".join(l + "\n" for l in keep))
PY
}
