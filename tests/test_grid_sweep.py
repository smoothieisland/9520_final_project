import grid_sweep


def _run(lr, val_loss, seed=0, status="ok", model="mlp", opt="sgd", loss="qlike", wd=0.0):
    return {"seed": seed, "model": model, "optimizer": opt, "loss": loss, "lr": lr,
            "weight_decay": wd, "val_loss": val_loss, "status": status}


def test_select_picks_lowest_validation_loss_per_cell():
    tune = [_run(0.1, 0.30), _run(0.01, 0.31), _run(0.1, 0.5, loss="mse"),
            _run(1.0, float("nan")), _run(10.0, 0.0, status="diverged"),
            {"seed": 0, "loss": "ols", "status": "ok"}]  # baselines are not cells
    best = grid_sweep.select(tune)
    assert set(best) == {("mlp", "sgd", "qlike"), ("mlp", "sgd", "mse")}
    assert best[("mlp", "sgd", "qlike")]["lr"] == 0.1


def test_select_falls_back_when_a_seed_diverges():
    tune = [_run(0.1, 0.30), _run(0.01, 0.31), _run(0.001, 0.32)]
    seeds = [_run(0.1, 0.3, seed=1), _run(0.1, None, seed=2, status="diverged")]
    assert grid_sweep.select(tune, seeds)[("mlp", "sgd", "qlike")]["lr"] == 0.01
    seeds.append(_run(0.01, None, seed=3, status="diverged"))
    assert grid_sweep.select(tune, seeds)[("mlp", "sgd", "qlike")]["lr"] == 0.001


def test_seed_tasks_refit_the_chosen_point_at_the_other_seeds():
    cfg = {"seeds": "0-2", "h": 1, "rule": "bottomk", "k": 100}
    tune = [_run(0.1, 0.30), _run(0.01, 0.31)]
    tasks = list(grid_sweep.seed_tasks(cfg, tune, "f", [_run(0.1, None, seed=1, status="diverged")]))
    assert [(t["seed"], t["lr"]) for t in tasks] == [(1, 0.01), (2, 0.01)]
    assert all(t["k"] == 100 and t["forecast_dir"] == "f" for t in tasks)


def test_a_seed_that_diverges_at_the_smallest_rate_is_untrainable():
    tune = [_run(0.1, 0.30), _run(0.01, 0.31), _run(0.001, 0.32)]
    seeds = [_run(0.1, None, seed=3, status="diverged"), _run(0.01, None, seed=3, status="diverged")]
    assert grid_sweep.select(tune, seeds)[("mlp", "sgd", "qlike")]["lr"] == 0.001
    seeds.append(_run(0.001, None, seed=3, status="diverged"))  # the smallest rate fails too
    assert grid_sweep.untrainable(tune, seeds) == {(("mlp", "sgd", "qlike"), 3)}
    assert grid_sweep.select(tune, seeds)[("mlp", "sgd", "qlike")]["lr"] == 0.1
    cfg = {"seeds": "0-3", "h": 1, "rule": "bottomk", "k": 100}
    assert [t["seed"] for t in grid_sweep.seed_tasks(cfg, tune, "f", seeds)] == [1, 2]
