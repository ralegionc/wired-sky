"""Tests that can fail: grid conservation, rotation, HEALPix geometry, link bookkeeping and a
small planted network."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from causal import amip_assumptions, f1_distance, fit_coefficients, link_sets, parent_sets, pcmciplus  # noqa: E402
from common import AREA, LAT, LON, Regridder, anomalies, bin_points, healpix_face_latlon  # noqa: E402
from regions import varimax  # noqa: E402


def test_regrid_conserves_global_mean_and_constants():
    lat = np.linspace(90, -90, 181)
    lon = np.arange(0, 360, 1.0)
    rg = Regridder(lat, lon)
    f = np.cos(np.deg2rad(lat))[:, None] ** 2 + 0.3 * np.sin(np.deg2rad(2 * lon))[None, :]
    out = rg(f)
    assert out.shape == (72, 144)
    assert np.allclose(rg(np.ones_like(f)), 1.0, atol=1e-6)
    w = np.cos(np.deg2rad(lat))
    src_mean = (f.mean(1) * w).sum() / w.sum()
    assert abs((out * AREA).sum() / AREA.sum() - src_mean) < 2e-3


def test_regrid_handles_reversed_and_shifted_grids():
    lat = np.linspace(-89.5, 89.5, 180)
    lon = np.arange(-179.5, 180, 1.0)
    f = np.sin(np.deg2rad(lat))[:, None] + np.cos(np.deg2rad(lon))[None, :]
    a = Regridder(lat, lon)(f)
    b = Regridder(lat[::-1], np.mod(lon, 360))(f[::-1])
    assert np.allclose(a, b, atol=1e-6)
    truth = np.sin(np.deg2rad(LAT))[:, None] + np.cos(np.deg2rad(LON))[None, :]
    assert np.abs(a - truth).max() < 0.01


def test_regrid_missing_values():
    lat = np.linspace(89.5, -89.5, 180)
    lon = np.arange(0.5, 360, 1.0)
    f = np.ones((180, 360))
    f[:, :180] = np.nan
    out = Regridder(lat, lon)(f)
    assert np.isnan(out[:, :71]).all() and np.allclose(out[:, 73:], 1.0)


def test_healpix_pixels_are_equal_area_and_cover_the_sphere():
    lat, lon = healpix_face_latlon(16)
    z = np.sin(np.deg2rad(lat)).ravel()
    assert abs(z.mean()) < 1e-12                      # symmetric about the equator
    rings, counts = np.unique(np.round(lat, 6), return_counts=True)
    assert rings.size == 4 * 16 - 1                   # 4 nside - 1 rings
    assert counts[:3].tolist() == [4, 8, 12] and counts[31] == 64 and counts.sum() == 12 * 16 * 16
    assert np.allclose(np.sort(z)[::-1], -np.sort(z))  # mirror symmetric
    g = bin_points(lat.ravel(), lon.ravel(), np.cos(np.deg2rad(lat)).ravel())
    assert np.isfinite(g).all()
    assert np.abs(g - np.cos(np.deg2rad(LAT))[:, None]).mean() < 0.03


def test_anomalies_remove_cycle_and_trend():
    t = np.arange(600)
    months = 1 + t % 12
    years = 1950 + t // 12
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((600, 3))
    x = 5 * np.sin(2 * np.pi * t / 12)[:, None] + 0.01 * t[:, None] + 1e-5 * t[:, None] ** 2 + noise
    a = anomalies(x, months, years, order=2)
    assert abs(np.corrcoef(a[:, 0], t)[0, 1]) < 0.02
    assert abs(np.corrcoef(a[:, 0], np.sin(2 * np.pi * t / 12))[0, 1]) < 0.02
    assert np.corrcoef(a[:, 0], noise[:, 0])[0, 1] > 0.93   # 36 of 600 degrees of freedom removed


def test_varimax_is_a_rotation_and_finds_simple_structure():
    rng = np.random.default_rng(1)
    simple = np.zeros((60, 3))
    simple[:20, 0] = simple[20:40, 1] = simple[40:, 2] = 1.0
    simple += 0.02 * rng.standard_normal(simple.shape)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    R = varimax(simple @ q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
    rec = np.abs(simple @ q @ R)
    assert (rec.max(1) > 0.9).all() and (np.sort(rec, 1)[:, 1] < 0.15).all()


def _var_data(T=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 4))
    for t in range(2, T):
        e = rng.standard_normal(4)
        x[t, 0] = 0.6 * x[t - 1, 0] + e[0]
        x[t, 1] = 0.5 * x[t - 1, 1] + 0.5 * x[t - 1, 0] + e[1]
        x[t, 2] = 0.4 * x[t - 1, 2] - 0.45 * x[t - 2, 1] + e[2]
        x[t, 3] = 0.5 * x[t - 1, 3] + e[3]
    return (x - x.mean(0)) / x.std(0)


def test_pcmciplus_recovers_a_planted_chain():
    x = _var_data()
    res = pcmciplus(x, tau_max=3, pc_alpha=0.05)
    g, v = res["graph"], res["val"]
    assert g[0, 1, 1] == "-->" and v[0, 1, 1] > 0
    assert g[1, 2, 2] == "-->" and v[1, 2, 2] < 0
    cross = [(i, j, t) for i in range(4) for j in range(4) for t in range(1, 4) if i != j and g[i, j, t] == "-->"]
    assert {(0, 1, 1), (1, 2, 2)} <= set(cross), cross
    assert len(cross) <= 3, cross                     # at most one chance link at a 5 percent FDR


def test_link_sets_distance_and_refit():
    x = _var_data()
    res = pcmciplus(x, tau_max=3, pc_alpha=0.05, link_assumptions=amip_assumptions(1, 4, 3))
    L = link_sets(res["graph"], res["val"], n_sst=1)
    assert (0, 1, 1, 1) in L["lagged_sst_atm"] and (1, 2, 2, -1) in L["lagged_atm_atm"]
    assert not L["lagged_atm_sst"]
    assert f1_distance(L, L) == 0.0
    empty = {k: set() for k in L}
    assert f1_distance(L, empty) == 1.0
    par = parent_sets(res["graph"], n_sst=1)
    theta, _ = fit_coefficients(x, par, 3, targets=[1, 2, 3])
    assert theta.size == sum(len(par[j]) for j in (1, 2, 3))
    k = [p for j in (1, 2, 3) for p in [(j, q) for q in par[j]]].index((1, (0, 1)))
    assert 0.25 < theta[k] < 0.6
