
import numpy as np
import torch

from gaussiandit.dit.model import build_model, loss, sample
from gaussiandit.dit.sampling import empty_box
from gaussiandit.dit.tokens import (LatentMap, PackedScenes, SampleConfig, Scene, TokenBatches, collate, decode_sample,
                                    detokenize, pack_split, sample_scene, token_array, tokenize)
from gaussiandit.dit.trainer import context_masks

F = 8                                     # small latent width for CPU tests


def _scene(rng, n=300):
    cells = np.unique(rng.integers(0, 12, (n, 3)), axis=0)
    return Scene(cells=cells, feats=rng.normal(size=(len(cells), F)).astype(np.float32), lo=np.array([3, -2, 0]),
                 shape=np.array([12, 12, 12]), floor=0, cell=0.32)


def test_tokenize_round_trip():
    rng = np.random.default_rng(0)
    sc = _scene(rng)
    for phase in ((0, 0, 0), (1, 0, 1)):
        tok = tokenize(sc, phase)
        x = token_array(tok, np.float32)
        assert x.shape[1] == 8 * F + 8
        cells, feats = detokenize(x, tok["blocks"], tok["phase"], sc.lo, F)
        order_a, order_b = np.lexsort(cells.T), np.lexsort((sc.cells + sc.lo).T)
        assert np.array_equal(cells[order_a], (sc.cells + sc.lo)[order_b])
        assert np.allclose(feats[order_a], sc.feats[order_b])


def test_latent_map_inverse():
    m = LatentMap(np.arange(F, dtype=np.float64), 2.5)
    z = np.random.default_rng(1).normal(size=(10, F)).astype(np.float32)
    assert np.allclose(m.decode(m.encode(z)), z, atol=1e-5)
    assert LatentMap.from_dict(m.as_dict()).scale == 2.5


def _latents(tmp_path, n_scenes=3):
    from gaussiandit.vae.codec import save_latents
    from gaussiandit.vae.config import VAEConfig
    rng = np.random.default_rng(0)
    d = tmp_path/"latents"/"train"
    d.mkdir(parents=True)
    cfg = VAEConfig()
    for i in range(n_scenes):
        c = np.unique(rng.integers(-10, 10, (400, 3)), axis=0).astype(np.int32)
        arr = dict(coords32=c, z=rng.normal(size=(len(c), F)).astype(np.float16),
                   occ8=np.packbits(rng.random((len(c), 64)) < 0.3, axis=1), duplicates=0)
        save_latents(d/f"s{i}.npz", arr, dict(domain="Test", source_id=f"s{i}"), "train", cfg, dict(checkpoint="x"))
    return d


def test_pack_sample_collate(tmp_path):
    d = _latents(tmp_path)
    lmap = LatentMap.fit(sorted(d.glob("*.npz")))
    pack_split(d, tmp_path/"packed", lmap)
    store = PackedScenes(tmp_path/"packed")
    assert len(store) == 3 and store.latent == F
    s = sample_scene(store, 0, np.random.default_rng(0), SampleConfig(max_tokens=64))
    assert len(s["x0"]) <= 64 and s["x0"].shape[1] == 8 * F + 8
    b = collate([s, sample_scene(store, 1, None, SampleConfig())])
    assert int(b["seq_counts"].sum()) == len(b["x0"]) == len(b["pos"])
    cells, z = decode_sample(b["x0"][: int(b["seq_counts"][0])].numpy().astype(np.float32), b["meta"][0], store.map, F)
    assert z.shape[1] == F and len(cells) == int((s["x0"][:, -8:] > 0).sum())
    batch = next(iter(TokenBatches(tmp_path/"packed", 2000, SampleConfig(max_tokens=512), seed=0)))
    assert int(batch["seq_counts"].sum()) <= 2000 or len(batch["seq_counts"]) == 1


def test_model_loss_and_sampler_cpu():
    torch.manual_seed(0)
    cfg = dict(token_dim=8 * F + 8, width=64, depth=2, head_dim=16, t_shift=6.0, flag_weight=16.0)
    model = build_model(cfg)
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(2):
        tok = tokenize(_scene(rng))
        samples.append(dict(x0=token_array(tok, np.float32), pos=tok["pos"], void=~tok["present"], blocks=tok["blocks"],
                            phase=tok["phase"], lo=np.zeros(3, np.int64), source_id="x", domain="", cell=0.32,
                            origin=[0, 0, 0], root_size=2.56))
    b = collate(samples)
    b["known"] = context_masks(b, np.random.default_rng(0), 0.5, 0.5)
    l, terms = loss(model, b, torch.Generator().manual_seed(0))
    assert torch.isfinite(l)
    l.backward()
    out = sample(model, b, steps=3, generator=torch.Generator().manual_seed(0))
    assert out.shape == b["x0"].shape
    assert torch.equal(out[b["known"]], b["x0"][b["known"]].float())


def test_empty_box_tokens():
    s = empty_box((3.2, 2.56, 2.56))
    assert s["x0"].shape == (5 * 4 * 4, 4104)          # 10 x 8 x 8 cells of 32 cm -> 5 x 4 x 4 blocks of 64 cm
    assert np.all(s["x0"][:, -8:] == -1)


def test_save_and_load_pretrained(tmp_path):
    from gaussiandit.dit.model import GaussianDiT
    from gaussiandit.dit.sampling import load_dit
    torch.manual_seed(0)
    cfg = dict(token_dim=8 * F + 8, width=64, depth=2, head_dim=16, t_shift=6.0, flag_weight=16.0)
    model = build_model(cfg)
    lmap = LatentMap(np.arange(F, dtype=np.float64), 0.94)
    model.save_pretrained(tmp_path/"m", lmap.as_dict(), step=7)
    assert (tmp_path/"m"/"config.json").is_file() and (tmp_path/"m"/"model.safetensors").is_file()
    loaded = GaussianDiT.from_pretrained(tmp_path/"m")
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values()))
    m2, c2, lm2, step = load_dit(tmp_path/"m", "cpu")
    assert step == 7 and lm2.scale == 0.94 and np.allclose(lm2.mean, lmap.mean) and c2["model"]["width"] == 64
