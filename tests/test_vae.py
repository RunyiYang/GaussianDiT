
import numpy as np
import pytest

from gaussiandit.vae.config import Schedule, VAEConfig
from gaussiandit.vae.model import DenseV3
from gaussiandit.vae.visit import VisitConfig, build_visit


def test_config_round_trip_and_shipped_config_is_the_default():
    cfg = VAEConfig.load("configs/vae/gaussiandit_vae.json")
    assert VAEConfig.from_dict(cfg.as_dict()).as_dict() == cfg.as_dict()
    d, default = cfg.as_dict(), VAEConfig().as_dict()
    for section in ("lattice", "visit", "render_loss", "dense", "optim", "schedule", "validation"):
        assert d[section] == default[section], section


def test_schedule_matches_the_paper_recipe():
    s, lr = Schedule(), 2e-4
    assert s.lr(0, lr, False) == pytest.approx(lr / 1000)
    assert s.lr(5000, lr, False) == pytest.approx(lr)
    assert s.lr(19_999, lr * 0.1, True) == 0.0                      # Chorus frozen in phase A
    assert s.lr(20_000, lr * 0.1, True) == pytest.approx(lr * 0.1 / 2000)
    assert s.lr(100_000, lr * 0.1, True) == pytest.approx(lr * 0.1)
    assert s.lr(290_000, lr, False) == pytest.approx(lr * 0.1)       # phase C
    assert s.lr(300_000, lr * 0.1, True) == pytest.approx(lr * 0.01)


def test_visit_config_from_json():
    v = VisitConfig.from_dict(dict(render_size=128, elevation=[-20, 70]))
    assert v.elevation == (-20, 70) and v.render_size == 128


def test_training_visit(store):
    from gaussiandit.data.units import make_units
    d = DenseV3()
    unit = make_units(store, 0, 1000)[0]
    v = build_visit(store, unit, np.random.default_rng(0), VisitConfig(), d)
    assert len(v["coords32"]) and v["c8"].shape == (v["n_own"], 3)
    assert len(v["render"]) <= d.regions_per_visit
    assert v["chorus"]["feat"].shape[1] == 11                      # colour 3, opacity 1, quaternion 4, scale 3
    det = build_visit(store, unit, np.random.default_rng(0), VisitConfig(), d, deterministic=True, render=False)
    det2 = build_visit(store, unit, np.random.default_rng(5), VisitConfig(), d, deterministic=True, render=False)
    assert np.array_equal(det["coords32"], det2["coords32"]) and not det["render"]
