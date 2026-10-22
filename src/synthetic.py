"""Synthetic return generator.

    r_{t+1} = mu(x_t) + B f_{t+1} + eps_{t+1},     mu(x_t) = m + c * s_t

  x_t   : features, z_{i,t} ~ N(0, I_p) i.i.d. over assets and months
  s_t   : standardized signal, s_t = M g(x_t) / kappa, so E||s_t||^2 / n = 1
  c     : signal scale, c = sigma * sqrt(SNR_cs), so SNR_cs = c^2 n / tr(M Sigma)
  f, eps: f ~ N(0, Sigma_f), eps ~ N(0, Sigma_eps), with B, Sigma_f, Sigma_eps, m, sigma
          from data.calibrate() (FF25, 1963-07 to 1994-12)

Each seed is one world (a rule g) plus its draws. A seed file stores the SNR-free parts
(features, signal, noise); get_dataset() applies m and c at load time, so every SNR level
reuses the same draws and smaller training sizes are prefixes of the largest one.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import data

N_FEATURES = 5
T_TRAIN_MAX = 960      # months; training sizes T <= this are prefixes
T_TEST = 10_000        # test months: features and true mu only, no noise needed
VAL_FRAC = 0.2         # last 20% of each training budget T is validation
SYNTHETIC_DIR = data.RAW_DIR.parent / "synthetic"

# Independent random streams per seed, so changing one part never shifts another.
_STREAM_WORLD, _STREAM_TRAIN_X, _STREAM_TRAIN_NOISE, _STREAM_TEST_X = range(4)


def _rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def center(v):
    """Subtract each month's cross-asset average (apply M along the asset axis)."""
    return v - v.mean(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Rules g: features (..., n, p) -> raw scores (..., n)
# ---------------------------------------------------------------------------

class LinearRule:
    """g(z) = beta' z, the same beta for every asset, beta ~ N(0, I_p)."""

    name = "linear"

    def __init__(self, rng, p=N_FEATURES):
        self.beta = rng.standard_normal(p)

    def raw(self, z):
        return z @ self.beta

    def kappa(self, n):
        # z_i i.i.d. N(0, I): g(z_i) i.i.d. with variance ||beta||^2, so
        # E||M g||^2 / n = (n - 1) / n * ||beta||^2.
        return float(np.sqrt((n - 1) / n) * np.linalg.norm(self.beta))

    def params(self):
        return {"beta": self.beta.tolist()}


RULES = {"linear": LinearRule}


def kappa_monte_carlo(rule, n, p=N_FEATURES, months=100_000, seed=0):
    """Generic kappa for rules without a closed form: sqrt(E||M g(Z)||^2 / n)."""
    z = np.random.default_rng(seed).standard_normal((months, n, p))
    return float(np.sqrt((center(rule.raw(z)) ** 2).mean()))


def signal(rule, z, kappa):
    return center(rule.raw(z)) / kappa


# ---------------------------------------------------------------------------
# Noise: B f + eps
# ---------------------------------------------------------------------------

def draw_noise(rng, cal, months):
    """(months, n) draws of B f + eps with f ~ N(0, Sigma_f), eps ~ N(0, Sigma_eps)."""
    L_f = np.linalg.cholesky(cal["Sigma_f"])
    L_e = np.linalg.cholesky(cal["Sigma_eps"])
    k = L_f.shape[0]
    # One row of k + n standard normals per month, so month t's draw does not depend on
    # how many months are requested (longer draws extend shorter ones).
    u = rng.standard_normal((months, k + L_e.shape[0]))
    f = u[:, :k] @ L_f.T
    eps = u[:, k:] @ L_e.T
    return f @ cal["B"].T + eps


# ---------------------------------------------------------------------------
# Generating and loading seed files
# ---------------------------------------------------------------------------

def generate_seed(seed, cal, rule="linear", t_train=T_TRAIN_MAX, t_test=T_TEST, p=N_FEATURES):
    """All SNR-free parts for one seed, as float64 arrays plus metadata."""
    n = cal["B"].shape[0]
    g = RULES[rule](_rng(seed, _STREAM_WORLD), p)
    kappa = g.kappa(n)

    z_train = _rng(seed, _STREAM_TRAIN_X).standard_normal((t_train, n, p))
    noise_train = draw_noise(_rng(seed, _STREAM_TRAIN_NOISE), cal, t_train)
    z_test = _rng(seed, _STREAM_TEST_X).standard_normal((t_test, n, p))

    return {
        "z_train": z_train,
        "s_train": signal(g, z_train, kappa),
        "noise_train": noise_train,
        "z_test": z_test,
        "s_test": signal(g, z_test, kappa),
        "meta": {"seed": seed, "rule": rule, "rule_params": g.params(), "kappa": kappa,
                 "n_assets": n, "n_features": p, "t_train": t_train, "t_test": t_test},
    }


def _git_commit():
    """HEAD commit, suffixed '-dirty' if src/ has uncommitted changes (None outside git)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    try:
        dirty = git("status", "--porcelain", "--", ".")
        return git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def seed_path(seed, rule="linear", root=SYNTHETIC_DIR):
    return Path(root) / rule / f"seed_{seed:03d}.npz"


def save_seed(parts, cal_path, root=SYNTHETIC_DIR):
    meta = dict(parts["meta"])
    meta["calibration_file"] = Path(cal_path).name
    meta["calibration_sha256"] = hashlib.sha256(Path(cal_path).read_bytes()).hexdigest()
    meta["git_commit"] = _git_commit()
    path = seed_path(meta["seed"], meta["rule"], root)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v.astype(np.float32) for k, v in parts.items() if k != "meta"}
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def load_seed(seed, rule="linear", root=SYNTHETIC_DIR):
    with np.load(seed_path(seed, rule, root)) as f:
        parts = {k: f[k].astype(np.float64) for k in f.files if k != "meta"}
        parts["meta"] = json.loads(str(f["meta"]))
    return parts


def split_sizes(T):
    """(train, val) months for a training budget of T months."""
    n_val = int(round(VAL_FRAC * T))
    return T - n_val, n_val


def get_dataset(seed, snr, T, rule="linear", cal=None, parts=None, root=SYNTHETIC_DIR):
    """Assemble one experiment's data from a saved seed.

    Train/val are the first T saved training months (val = the last VAL_FRAC of them);
    test is all saved test months. Shapes: x (months, n, p); r, mu (months, n).
    The model may use x and r; mu is for evaluation only.
    """
    cal = cal if cal is not None else data.load_calibration()
    parts = parts if parts is not None else load_seed(seed, rule, root)
    if T > parts["z_train"].shape[0]:
        raise ValueError(f"T={T} exceeds the {parts['z_train'].shape[0]} saved training months")

    c = cal["sigma"] * np.sqrt(snr)
    mu_train = cal["m"] + c * parts["s_train"][:T]
    r_train = mu_train + parts["noise_train"][:T]
    n_tr, _ = split_sizes(T)
    return {
        "x_train": parts["z_train"][:n_tr], "r_train": r_train[:n_tr], "mu_train": mu_train[:n_tr],
        "x_val": parts["z_train"][n_tr:T], "r_val": r_train[n_tr:], "mu_val": mu_train[n_tr:],
        "x_test": parts["z_test"], "mu_test": cal["m"] + c * parts["s_test"],
        "Sigma": cal["Sigma"], "m": cal["m"], "c": c, "snr": snr, "T": T, "seed": seed,
    }
