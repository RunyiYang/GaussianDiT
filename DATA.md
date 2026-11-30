# Data

This guide covers every data stage behind GaussianDiT, from the source 3DGS reconstructions to the token stores the
DiT trains on. All paper numbers use the split **full_A**: 6,367 train / 13 val / 934 test scenes from 7 datasets.

| # | Stage | Command | Output | Size (full_A) |
|---|---|---|---|---|
| 0 | Source 3DGS scenes | download (§1) | one PLY per scene | 2.0 TB |
| 1 | Tiled Gaussian store | `scripts/data/convert_scenes.py` | `<store>/<source_id>/` | 524 GB |
| 2 | Unit manifests | `scripts/data/build_manifests.py` | `<manifests>/{train,val,test}.jsonl` | 12 MB |
| 3 | VAE latents | `scripts/export_latents.py` | `<latents>/<split>/<source_id>.npz` | 185 GB |
| 4 | DiT token stores | `scripts/prepare_dit_data.py` | `<latents>/packed/<split>/` | 183 GB |

Stages 1, 2 and 4 run on CPU and resume where they stopped; stage 3 needs GPUs and the trained VAE. The tokens
(§5) are built on the fly by the DiT data loader. To train only the DiT, start from the released latents (§6) and
skip stages 0–3.

## 1. Source scenes

Every scene is one optimised 3DGS reconstruction in metric scale, z up. We use released reconstructions as they are,
with no optimisation of our own:

| Domain | Source (Hugging Face repo @ revision) | One scene = | Scenes | Gaussians / scene |
|---|---|---|---|---|
| ARKitScenes | `GaussianWorld/arkitscenes_mcmc_3dgs` @ `097fb639` | scan | 1,290 | ≤ 1.2 M |
| Hypersim | `GaussianWorld/hypersim_mcmc_3dgs` @ `a4a7cc8e` | scene | 455 | ≤ 3.0 M |
| InteriorGS | `spatialverse/InteriorGS` @ `334dfeea` (`<house>/3dgs_compressed.ply`) | house | 1,000 | 0.3–2.4 M |
| Matterport3D | `GaussianWorld/matterport3d_region_mcmc_3dgs` @ `321fa968` | region | 1,982 | 1.0 M |
| Replica | `GaussianWorld/replica_mcmc_3dgs` @ `6ce496a3` | scene | 18 | 1.5 M |
| ScanNet | SceneSplat-7K ScanNet MCMC-3DGS (1.5 M version) | scan | 1,613 | 1.5 M |
| ScanNet++ v2 | SceneSplat-7K ScanNet++ v2 MCMC-3DGS | scan | 956 | ≥ 1.5 M |

The ScanNet, ScanNet++, ARKitScenes, Hypersim, Matterport3D and Replica fits are part of
[SceneSplat-7K](https://huggingface.co/datasets/GaussianWorld/scene_splat_7k). Access to each dataset follows its
original license; please request it from the providers.

The released split lists name every scene (`assets/splits/full_A/sources.tsv`: `source_id, split, domain,
num_gaussians, extent_x/y/z_m`). The id prefixes are:

| Prefix | Dataset | Prefix | Dataset |
|---|---|---|---|
| `arkitscenes_` | ARKitScenes | `replica_` | Replica |
| `hypersim_` | Hypersim | `scannet_` | ScanNet |
| `interiorgs_` | InteriorGS | `scannetpp_` | ScanNet++ |
| `mp3d_` | Matterport3D | | |

Not used: 3RScan (excluded before the final split), Matterport3D whole-house fits (we use the region fits), and
ScanNet++ v1 (we use the v2 fits).

## 2. Tiled Gaussian store (`scripts/data/convert_scenes.py`)

```bash
# inventory.jsonl, one scene per line:
# {"source_id": "scannetpp_0a5c013435", "domain": "ScanNet++", "path": "/raw/scannetpp/0a5c013435.ply"}
# InteriorGS lines also carry "reader": "interiorgs_ply" (the compressed PLY is decoded by the reader)
python scripts/data/convert_scenes.py --inventory inventory.jsonl --store data/store --workers 16
```

**Readers.**
- `3dgs_ply`: standard binary 3DGS PLY.
  - colour = clip(0.5 + C0 · f_dc, 0, 1)
  - opacity = sigmoid(opacity)
  - scales = exp(scale_*)
  - rotation = `rot_0..3` (wxyz)
  - higher-order SH coefficients are ignored
- `interiorgs_ply`: decodes the SuperSplat-compressed InteriorGS PLY (`gaussiandit/data/interiorgs.py`). It
  reproduces the released store bit for bit.

The VAE models view-independent (degree-0) colour, so every render target is a DC-only render.

**Repairs.** Nothing is silently dropped, and every repair is counted in `meta.json["record"]`:
- zero linear scales are floored to 2⁻²⁴ m;
- non-finite rows and zero quaternions are dropped;
- colour channels outside [0, 1] are clipped.

**Frame.** The only coordinate change is a translation: the xy bounding-box midpoint goes to 0 and the lowest
Gaussian to z = −1.28 m. There is no rotation or scaling. The translation is stored in `meta.json["translation"]`,
and the *evaluation frame* = `means.npy + translation`.

**Lattice.** One global lattice is shared by every scene. The store records it in `lattice.json` and refuses to mix
lattices.

| Parameter | Value |
|---|---|
| origin | (−5.12, −5.12, −1.28) m |
| root cell | 2.56 m (depth 0) |
| tile | 4 × 4 × 2 roots = 10.24 × 10.24 × 5.12 m |
| leaves | depth 5 = 8 cm |
| halo | depth 1 (1.28 m) |

Cell sizes by depth are 2.56 / 1.28 / 0.64 / **0.32** (the VAE latent cell) / 0.16 / **0.08** m. Every Gaussian is
owned by exactly one 8 cm leaf through its mean. Rows are sorted by (tile, root, Morton code), so every node at
every depth is a contiguous row range.

**Per scene** (`<store>/<source_id>/`):

| File | Content |
|---|---|
| `gaussians/means.npy` | float32 [N,3], metres, **source frame** (add `translation`) |
| `gaussians/log_scales.npy` | float32 [N,3], natural log of the scale in metres |
| `gaussians/quats.npy` | float16 [N,4], wxyz, w ≥ 0 (re-normalise after loading) |
| `gaussians/opacities.npy` | float16 [N], activated, in [0, 1] |
| `gaussians/colors.npy` | float16 [N,3], RGB in [0, 1] |
| `gaussians/row_ids.npy` | int64 [N], the row in the source file |
| `tiles.npz` | tile coordinates and row ranges; per tile the complete octree (node depth, parent, row range, lattice coordinate); halo cells |
| `meta.json` | source path and SHA256, lattice, translation, extent, repair record, ownership audit |

A scene takes 48 bytes per Gaussian. The full store holds 7,314 scenes and 9.55 B Gaussians (524 GB). Load a scene
in the evaluation frame with `gaussiandit.evaluation.load_gt(store, source_id)`, or with
`gaussiandit.data.store.SourceStore(path).gather(rows)`.

## 3. Splits and manifests (`scripts/data/build_manifests.py`)

```bash
python scripts/data/build_manifests.py --store data/store --splits assets/splits/full_A --out data/manifests
```

**Splits.** `assets/splits/full_A/{train,val,test}.txt` list the scenes. Splits are made per building / rescan
group, so no group appears in two splits:

| Domain | Group |
|---|---|
| ScanNet | scene (with its rescans) |
| ARKitScenes | visit |
| Matterport3D | house (all its regions) |
| Hypersim | scene |
| Replica | apartment |
| InteriorGS | floor plan |

Test sets:
- ScanNet test = the official val set.
- ScanNet++ test = `nvs_sem_val`.
- Matterport3D test = the official test houses.
- Hypersim test = the release's own test split.
- ARKitScenes, Replica and InteriorGS test sets are held-out groups chosen by salted hash.

No test scene was used to train the Chorus encoder; the official sets Chorus trained on are in our train split.
Val holds 13 scenes (2 per domain, 1 for Replica), which the VAE trainer uses for monitoring.

| Domain | Train scenes / groups | Val | Test scenes / groups | Train Gaussians | Test Gaussians |
|---|---|---|---|---|---|
| ARKitScenes | 1,234 / 613 | 2 | 54 / 26 | 1.42 B | 0.06 B |
| Hypersim | 407 / 407 | 2 | 46 / 46 | 1.01 B | 0.12 B |
| InteriorGS | 897 / 832 | 2 | 101 / 98 | 0.63 B | 0.08 B |
| Matterport3D | 1,610 / 72 | 2 | 370 / 18 | 1.61 B | 0.37 B |
| Replica | 16 / 11 | 1 | 1 / 1 | 0.02 B | 0.00 B |
| ScanNet | 1,299 / 663 | 2 | 312 / 142 | 1.95 B | 0.47 B |
| ScanNet++ | 904 / 904 | 2 | 50 / 50 | 1.70 B | 0.10 B |
| **Total** | **6,367 / 3,502** | **13** | **934 / 381** | **8.35 B** | **1.19 B** |

**Units.** A manifest line describes one scene and how it is cut into *units*, the piece one VAE training visit
encodes:
1. A tile with ≥ 50,000 Gaussians (or ≥ 25 % of the scene) starts a unit.
2. A sparse tile next to it joins it.
3. The remaining sparse tiles form a unit when they hold ≥ 20,000 Gaussians.
4. Otherwise they are *stray tiles*: not trained on, but still encoded at evaluation and latent export.
5. A unit whose Chorus input exceeds 1.4 M points (2 cm grid, own + halo Gaussians) is split: first into compact
   tile groups, then into blocks of root cells (`roots`).

With these settings the units are deterministic:

| Split | Units | Stray tiles (Gaussians) |
|---|---|---|
| Train | 14,149 | 4,267 (376 K) |
| Test | 2,154 | 513 (45 K) |

```json
{"source_id": "...", "domain": "ScanNet", "split": "train", "store": "/abs/path/data/store/<source_id>",
 "rows": 1500000, "tiles": 2, "extent_m": [7.1, 5.3, 2.9],
 "units": [{"tiles": [0, 1], "rows": 1500000, "roots": [], "grid_points": -1}],
 "stray_tiles": [], "stray_rows": 0}
```

`grid_points = -1` means the unit holds fewer Gaussians than the budget, so it was not counted.

## 4. VAE latents (`scripts/export_latents.py`)

```bash
torchrun --nproc_per_node 8 scripts/export_latents.py --vae GaussianDiT/GaussianVAE \
    --manifest data/manifests/train.jsonl,data/manifests/val.jsonl,data/manifests/test.jsonl \
    --splits train,val,test --out data/latents
```

Every unit and stray tile of a scene is encoded with the EMA weights. The latent is the posterior mean, with no
noise and no masking.

The VAE encodes the scene's **dense set**: the occupied 32 cm cells, dilated by one cell inside the occupied 2.56 m
roots. Cells outside the dense set have no latent.

`<latents>/<split>/<source_id>.npz`:

| Key | dtype, shape | Content |
|---|---|---|
| `coords32` | int32 [N,3] | lattice coordinates of the 32 cm cells; centre = origin + (c + 0.5) · 0.32 m (evaluation frame) |
| `z` | float16 [N,512] | posterior mean (RMS 1 per cell) |
| `occ8` | uint8 [N,8] | `np.packbits` of the 64 bits saying which 8 cm sub-cells hold a Gaussian with opacity ≥ 0.01 |
| `meta` | JSON string | source_id, domain, split, origin, root_size, cell, dense_margin, latent size, checkpoint |

| Split | Scenes | Cells | Size |
|---|---|---|---|
| train | 6,367 | 154.6 M | 161 GB |
| val | 13 | 0.18 M | 0.2 GB |
| test | 934 | 22.0 M | 23 GB |

## 5. DiT token stores (`scripts/prepare_dit_data.py`)

```bash
python scripts/prepare_dit_data.py --latents data/latents --splits train,val,test
```

**Latent map.** `latent_map.npz` holds the per-channel mean of the train latents and one global scale, the square
root of the mean per-channel variance. They are fit on 800 random train scenes. Features are (z − mean) / scale.
The released VAE has scale 0.94006. The same map is used for every split. The DiT checkpoints store it too, so
sampling does not need the data.

**Packed split** `<latents>/packed/<split>/`. The trainer memory-maps it, so all ranks on a node share the page
cache.

| File | Content |
|---|---|
| `cells.npy` | int32 [N,3], all scenes concatenated (sorted by source_id) |
| `feats.npy` | float16 [N,512], mapped latents |
| `occupied.npy` | bool [N], the cell holds ≥ 1 Gaussian (used for the scene box) |
| `index.json` | per scene: row range, source_id, domain, cell, origin, root_size |
| `latent_map.npz` | the map above |

**Tokens** (built on the fly by `gaussiandit.dit.tokens.sample_scene`):
- **Scene box.** Per axis, the 0.5–99.5 % quantiles of the occupied cells, widened by one cell. The floor is the
  0.5 % z-quantile.
- **Tokens.** The box is tiled by 64 cm blocks of 2 × 2 × 2 cells, and **every block of the box is a token**, empty
  ones included. In training a random patch phase in {0, 1}³ shifts the block grid by one cell.
- **Token vector.** 8 · 512 + 8 = **4104** dims: the 8 cells' features (cell-major, sub-cell
  i ↔ ((i>>2)&1, (i>>1)&1, i&1)), then 8 presence flags (+1 = cell in the dense set, −1 = void). Void cells have
  zero features and are never decoded.
- **Position.** The block centre: x and y in metres from the box corner, z = height above the floor. The DiT uses
  3D RoPE on it plus a Fourier embedding of the height.
- **Crops.** A scene with more than 4,096 tokens is cropped to a random xy window over the full height (best of 4 by
  occupied blocks). This affects 30 % of training scenes, mostly Hypersim, InteriorGS and Matterport3D.

Median tokens per train scene:

| ARKitScenes | Hypersim | InteriorGS | Matterport3D | Replica | ScanNet | ScanNet++ | All |
|---|---|---|---|---|---|---|---|
| 858 | 6,048 | 5,580 | 4,914 | 1,837 | 1,144 | 704 | 1,632 |

## 6. Released data

| Item | Content | Size |
|---|---|---|
| this repository: `assets/` | split lists; the 8 evaluation cameras per val / test scene; the 64 generation-evaluation templates and their reference cameras | 3 MB |
| models (coming soon, by the end of December 2026) | `GaussianDiT/GaussianVAE`, `GaussianDiT/GaussianDiT-B`, `GaussianDiT/GaussianDiT-L` on the Hugging Face Hub | 4.7 GB |
| latents (to be released) | `packed/{train,val,test}` of the released VAE: everything the DiT needs | 183 GB |
| store (to be released, subject to the dataset licenses) | the converted scenes of §2 | 524 GB |

The evaluation cameras (`assets/view_cache/<split>/<source_id>.json`) were chosen once on each source scene: 8 views
at eye height, 384 × 288, kept if the source covers ≥ 70 % of the image. Keep them fixed when comparing methods.
