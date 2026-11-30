import json

import numpy as np

from gaussiandit.data.units import Unit, grid_points, make_units, read_manifest, source_units, split_to_budget, unit_layout


def test_store_translation_and_round_trip(store):
    g = store.gather(np.arange(store.meta["rows"]))
    m = g["means"]
    # evaluation frame: xy bounding-box midpoint at 0, lowest Gaussian at z = -1.28 m
    assert np.allclose((m[:, :2].min(0) + m[:, :2].max(0)) / 2, 0, atol=1e-3)
    assert abs(m[:, 2].min() + 1.28) < 1e-3
    assert np.allclose(np.linalg.norm(g["quats"], axis=1), 1, atol=1e-3)
    assert g["opacities"].min() >= 0 and g["opacities"].max() <= 1


def test_units_partition_rows(store):
    units, strays = make_units(store, 0, 1000, return_strays=True)
    rows = []
    for u in units:
        own, nodes = unit_layout(store, u)
        rows.append(own)
    rows = np.concatenate(rows)
    stray_rows = int(store.tables["tile_count"][strays].sum()) if strays else 0
    assert len(np.unique(rows)) == len(rows) == store.meta["rows"] - stray_rows


def test_split_to_budget_keeps_every_row(tmp_path):
    from conftest import write_ply
    from gaussiandit.data.sources import build_store
    from gaussiandit.data.store import Lattice, SourceStore
    write_ply(tmp_path/"big.ply", n=20000, extent=(9.5, 7.5, 2.4))         # 4 x 3 roots: blocks of roots fit a budget
    build_store(dict(source_id="big", domain="Test", path=str(tmp_path/"big.ply"), reader="3dgs_ply"), tmp_path/"s",
                Lattice((-5.12, -5.12, -1.28), 2.56, (4, 4, 2), 5, 1))
    store = SourceStore(tmp_path/"s"/"big")
    unit = make_units(store, 0, 1000)[0]
    n = grid_points(store, unit, 0.02)
    assert split_to_budget(store, unit, 0.02, n) == [(unit, n)]
    budget = int(0.8 * n)
    parts = split_to_budget(store, unit, 0.02, budget)
    assert len(parts) > 1 and sum(u.rows for u, _ in parts) == unit.rows
    assert all(g <= budget for _, g in parts)


def test_manifest_round_trip(tmp_path, store):
    units = make_units(store, 0, 1000)
    row = dict(source_id="room", domain="Test", split="test", store=str(store.path),
               units=[dict(tiles=list(u.tiles), rows=u.rows, roots=list(u.roots)) for u in units], stray_tiles=[])
    (tmp_path/"m.jsonl").write_text(json.dumps(row) + "\n")
    r = read_manifest(tmp_path/"m.jsonl")[0]
    assert all(isinstance(u, Unit) for u in r["units"])
    assert len(source_units(r)) == len(units)
