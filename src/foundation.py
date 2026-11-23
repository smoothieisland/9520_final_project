"""Pretrained time-series models as score models, with SharedMLP's interface.

    (days, n, 100) z-scored log variance lags -> (days, n) forecast log variance, float64, CPU

so train.py, the losses and the optimizers run on them unchanged. Weights are float32 and
live on the GPU if there is one; train.py's .double() is ignored. The z-scoring is undone
with the panel's per-lag scaler, so a model sees log annualized variance (or, for names
ending in _raw, annualized variance), one series per stock and day, and its own per-series
normalization does the rest. The one-step-ahead forecast is the score.

  chronos_bolt_small : Chronos-Bolt Small, median quantile; all 100 days
  ttm_r2.1           : TTM 90-30-ft-r2.1, point forecast; last 90 days, daily frequency token
  timesfm_1.0        : TimesFM 1.0 200M, point forecast; last 96 days (3 patches of 32). It is
                       normalized by its first patch with 3+ values, so padding 100 days to
                       128 would leave 4 values to set the scale.

Stocks with a missing lag (features exactly 0) are ineligible and skipped; they get the
constant out_shift. Every seed starts from the same pretrained weights, so seeds differ
only in batch order and dropout. Set HF_HOME and HF_HUB_OFFLINE=1 on compute nodes.
"""

import importlib.util
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

CHUNK = int(os.environ.get("FM_CHUNK", 4096))   # series per forward pass
MIN_VARIANCE = 1e-6                              # floor on a raw-variance forecast before the log
REVISIONS = {"amazon/chronos-bolt-small": "772f3d25d38aec6d914c8949dab4462e2d46f5d8",
             "ibm-granite/granite-timeseries-ttm-r2": "90-30-ft-r2.1",
             "google/timesfm-1.0-200m-pytorch": "main"}
_SCALER = {}


def set_scaler(mean, std):
    """Per-lag mean and std that z-scored the features (tests; otherwise the 2025 panel's)."""
    _SCALER["mean"], _SCALER["std"] = (torch.as_tensor(a, dtype=torch.float64) for a in (mean, std))


def scaler():
    if not _SCALER:
        import panel_2025
        d = panel_2025.get(1)
        set_scaler(d.x_mean, d.x_std)
    return _SCALER["mean"], _SCALER["std"]


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Pretrained(nn.Module):
    """Subclasses set self.net in load() and map (batch, context) inputs to (batch,) forecasts."""

    context = 100

    def __init__(self, p, out_scale=1.0, out_shift=0.0, raw=False):
        super().__init__()
        self.mean, self.std = scaler()
        if len(self.mean) != p:
            raise ValueError(f"the scaler has {len(self.mean)} lags, the features have {p}")
        self.raw, self.fill = raw, float(out_shift)
        self.net = self.load().float().to(device())
        self.eval()

    def double(self):
        return self

    def load(self):
        raise NotImplementedError

    def forecast(self, x):
        raise NotImplementedError

    def _score(self, log_v):
        if not self.raw:
            return self.forecast(log_v)
        return self.forecast(log_v.exp()).clamp_min(MIN_VARIANCE).log()

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        idx = (flat != 0).all(-1).nonzero().squeeze(-1)   # features are 0 only where a lag is missing
        log_v = (flat[idx] * self.std + self.mean)[:, -self.context:].float()
        out = torch.full((len(flat),), self.fill, dtype=torch.float64)
        scores = []
        for part in log_v.split(CHUNK):
            part = part.to(device())
            if torch.is_grad_enabled():   # keep one chunk's activations at a time
                s = checkpoint(self._score, part, use_reentrant=False)
            else:
                s = self._score(part)
            scores.append(s.double().cpu())
        if scores:
            out = out.index_put((idx,), torch.cat(scores))
        return out.reshape(x.shape[:-1])


class ChronosBoltSmall(Pretrained):
    repo = "amazon/chronos-bolt-small"

    def load(self):
        from chronos import ChronosBoltPipeline
        return ChronosBoltPipeline.from_pretrained(self.repo, revision=REVISIONS[self.repo]).model

    def forecast(self, x):
        q = list(self.net.chronos_config.quantiles).index(0.5)
        return self.net(context=x).quantile_preds[:, q, 0]


class TTM(Pretrained):
    repo, context, daily_token = "ibm-granite/granite-timeseries-ttm-r2", 90, 8

    def load(self):
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction
        return TinyTimeMixerForPrediction.from_pretrained(self.repo, revision=REVISIONS[self.repo])

    def forecast(self, x):
        token = torch.full((len(x),), self.daily_token, dtype=torch.long, device=x.device)
        return self.net(past_values=x[..., None], freq_token=token, return_loss=False).prediction_outputs[:, 0, 0]


def timesfm_decoder():
    """timesfm's torch decoder module, loaded without the package's other imports."""
    root = Path(importlib.util.find_spec("timesfm").origin).parent
    spec = importlib.util.spec_from_file_location("timesfm_decoder", root / "pytorch_patched_decoder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TimesFM(Pretrained):
    repo, context = "google/timesfm-1.0-200m-pytorch", 96

    def load(self):
        from huggingface_hub import hf_hub_download
        mod = timesfm_decoder()
        net = mod.PatchedTimeSeriesDecoder(mod.TimesFMConfig())
        path = hf_hub_download(self.repo, "torch_model.ckpt", revision=REVISIONS[self.repo])
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return net

    def forecast(self, x):
        freq = torch.zeros((len(x), 1), dtype=torch.long, device=x.device)   # 0 = daily and finer
        return self.net(x, torch.zeros_like(x), freq)[:, -1, 0, 0]           # last patch, step 1, point


def _raw(cls):
    return lambda p, out_scale=1.0, out_shift=0.0: cls(p, out_scale, out_shift, raw=True)


MODELS = {"chronos_bolt_small": ChronosBoltSmall, "ttm_r2.1": TTM, "timesfm_1.0": TimesFM}
MODELS.update({f"{k}_raw": _raw(v) for k, v in list(MODELS.items())})


def download():
    """Fetch every checkpoint into HF_HOME (run on the login node)."""
    set_scaler([0.0] * 100, [1.0] * 100)
    for name in ("chronos_bolt_small", "ttm_r2.1", "timesfm_1.0"):
        try:
            m = MODELS[name](100)
            print(f"{name}: ok, {sum(p.numel() for p in m.parameters()):,} parameters", flush=True)
        except Exception as e:  # noqa: BLE001  report and go on to the next model
            print(f"{name}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    download()
