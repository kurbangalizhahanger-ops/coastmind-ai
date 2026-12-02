"""JSON export: encoding round-trip, schema completeness, small scale factors survive."""

import json

import numpy as np
import pytest

from coastmind.experiments.runner import run_scenario
from coastmind.experiments.scenarios import named_scenarios
from coastmind.export.csv_export import snapshot_to_csv
from coastmind.export.json_export import _clean, decode_array, encode_array, scenario_to_json, write_json


def test_encode_decode_roundtrip_with_nan():
    a = np.array([[1.234, -5.0, np.nan], [0.0, 2e-3, 7.5]])
    enc = encode_array(a, "m")
    back = decode_array(enc, a.shape)
    ok = np.isfinite(a)
    assert np.all(np.isnan(back[~ok]))
    np.testing.assert_allclose(back[ok], a[ok], atol=enc["scale"])


def test_tiny_values_keep_nonzero_scale():
    q = np.array([1e-7, 3e-4, 5e-5])
    enc = _clean(encode_array(q, "m^2/s"))     # cleaning must not round the scale to zero
    assert enc["scale"] > 0
    np.testing.assert_allclose(decode_array(enc, q.shape), q, rtol=1e-3, atol=enc["scale"])


def test_scenario_json_schema(cfgs, tmp_path):
    sc = named_scenarios(cfgs["scenarios"])["S2"]
    ds = run_scenario(sc, None, cfgs, nx=20, duration_s=2700.0, spinup_s=1800.0, output_interval_s=450.0)
    doc = scenario_to_json(ds, sc, cfgs, None, None)
    for key in ("schema_version", "project_version", "simulation_id", "scenario_id", "timestamp_utc", "grid",
                "coordinate_system", "bathymetry", "fields", "masks", "time", "forcing", "sediment"):
        assert key in doc
    nt = ds.sizes["time"]
    for name in ("eta", "h", "u", "v", "z_b", "q_mag", "tau_max", "hs_local"):
        f = doc["fields"][name]
        arr = decode_array(f, tuple(f["shape"]))
        assert arr.shape == (nt, 20, 20) and f["units"]
    np.testing.assert_allclose(decode_array(doc["fields"]["u"], (nt, 20, 20))[-1][~ds.mask_solid.values.astype(bool)],
                               ds.u.values[-1][~ds.mask_solid.values.astype(bool)], atol=1e-3)
    size = write_json(doc, tmp_path / "s.json")
    assert size > 0 and json.loads((tmp_path / "s.json").read_text())["grid"]["nx"] == 20
    csv = snapshot_to_csv(ds, nt - 1, tmp_path / "s.csv")
    assert csv.exists()
