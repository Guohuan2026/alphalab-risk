"""Features: hand-checked formulas, publication lags, staleness, point-in-time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphalab.core.calendar import trading_sessions
from alphalab.core.lookahead import assert_point_in_time, check_point_in_time
from alphalab.data.providers.fred import parse_fred_csv
from alphalab.data.providers.treasury import TreasurySource, parse_treasury_csv
from alphalab.features import (
    align_asof,
    assemble_inputs,
    build_features,
    next_day_loss,
    series_name,
)
from alphalab.returns.core import compute_daily_returns


@pytest.fixture
def inputs(synthetic_prices) -> pd.DataFrame:
    a = synthetic_prices[synthetic_prices["security_id"] == "AAA"].set_index("date")
    rets = compute_daily_returns(synthetic_prices, "raw")
    ret = rets[rets["security_id"] == "AAA"].set_index("date")["ret"]
    rng = np.random.default_rng(0)
    n = len(a)
    return pd.DataFrame(
        {
            "ret": ret,
            "open": a["open"],
            "high": a["high"],
            "low": a["low"],
            "close": a["close"],
            "vix": 20 * np.exp(np.cumsum(rng.normal(0, 0.05, n))),
            "t10y3m": 2 + np.cumsum(rng.normal(0, 0.02, n)),
        },
        index=a.index,
    ).iloc[1:]  # drop the first row (no return yet)


def _build(x: pd.DataFrame) -> pd.DataFrame:
    return build_features(x, log_change_levels=["vix"], diff_levels=["t10y3m"])


# ---------- names and parsing ----------
def test_series_name():
    assert series_name("^VIX") == "vix"
    assert series_name("T10Y3M") == "t10y3m"
    assert series_name("XIU.TO") == "xiu_to"


def test_parse_fred_csv_drops_missing():
    text = "observation_date,BAA10Y\n2024-03-28,1.70\n2024-03-29,.\n2024-04-01,\n2024-04-02,1.68\n"
    df = parse_fred_csv(text, "BAA10Y")
    assert list(df["date"].dt.strftime("%m-%d")) == ["03-28", "04-02"]
    assert df["value"].tolist() == [1.70, 1.68]
    with pytest.raises(ValueError, match="no column"):
        parse_fred_csv(text, "T10Y3M")


TREASURY_CSV = (
    'Date,"1 Mo","3 Mo","10 Yr","30 Yr"\n'
    "01/03/2024,5.54,5.48,3.91,4.05\n"
    "01/02/2024,5.55,5.46,3.95,4.08\n"
    "12/29/2023,5.60,,3.88,4.03\n"
)


def test_parse_treasury_csv():
    df = parse_treasury_csv(TREASURY_CSV)
    by = {k: g.set_index("date")["value"] for k, g in df.groupby("security_id")}
    assert set(by) == {"UST10Y", "UST3M"}  # only the two yields the spread needs
    assert by["UST10Y"].tolist() == [3.88, 3.95, 3.91]  # oldest first
    assert by["UST3M"].index.min() == pd.Timestamp("2024-01-02")  # empty cell dropped, not filled
    with pytest.raises(ValueError, match="no column"):
        parse_treasury_csv("<html>maintenance</html>\n")


def test_treasury_fetch_reads_each_year_once_and_cuts_to_the_range(monkeypatch):
    asked = []

    def fake(self, url):
        year = int(url.split("rates.csv/")[1][:4])
        asked.append(year)
        head = 'Date,"3 Mo","10 Yr"\n'
        return head + ("" if year == 2025 else f"12/31/{year},1.00,3.00\n01/02/{year},1.00,2.00\n")

    monkeypatch.setattr(TreasurySource, "_download", fake)
    source = TreasurySource(pause_seconds=0)
    df = source.fetch("2023-06-30", "2024-01-31")
    assert asked == [2023, 2024]
    assert sorted(df["date"].dt.strftime("%Y-%m-%d").unique()) == ["2023-12-31", "2024-01-02"]
    with pytest.raises(RuntimeError, match="no yields for 2025"):  # never a silent gap
        source.fetch("2024-06-30", "2025-06-30")
    with pytest.raises(ValueError, match="start in 1990"):
        source.fetch("1989-01-01", "1991-01-01")


# ---------- as-of alignment and publication lag ----------
def test_lag_one_session():
    # Values observed Thu 2024-03-28 and Mon 04-01 (Fri 03-29 = Good Friday, NYSE closed).
    obs = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-03-28", "2024-04-01"]))
    sess = trading_sessions("2024-03-27", "2024-04-03")  # Wed Thu Mon Tue Wed
    lag0 = align_asof(obs, sess, lag_sessions=0)
    lag1 = align_asof(obs, sess, lag_sessions=1)
    assert lag0.tolist()[1:] == [1.0, 2.0, 2.0, 2.0] and np.isnan(lag0.iloc[0])  # same-day
    # With lag 1, Thursday's value is first usable on Monday (the next session), and
    # Monday's value on Tuesday: you can only use what was published by your close.
    assert np.isnan(lag1.iloc[0]) and np.isnan(lag1.iloc[1])
    assert lag1.tolist()[2:] == [1.0, 2.0, 2.0]


def test_stale_series_becomes_nan():
    obs = pd.Series([5.0], index=pd.to_datetime(["2024-01-02"]))  # series then stops
    sess = trading_sessions("2024-01-02", "2024-01-31")
    out = align_asof(obs, sess, max_stale_sessions=5)
    assert out.iloc[:6].notna().all() and out.iloc[6:].isna().all()


def test_align_asof_is_point_in_time():
    obs = pd.Series(np.arange(40.0), index=trading_sessions("2024-01-02", "2024-03-01")[::1][:40])
    sess = trading_sessions("2024-01-02", "2024-03-01")
    full = align_asof(obs, sess, lag_sessions=1)
    for d in sess[5::7]:
        trunc = align_asof(obs.loc[:d], sess[sess <= d], lag_sessions=1)
        assert trunc.loc[d] == full.loc[d] or (np.isnan(trunc.loc[d]) and np.isnan(full.loc[d]))


# ---------- feature formulas ----------
def test_realized_variance_and_drawdown_by_hand():
    idx = trading_sessions("2024-01-02", "2024-01-31")
    r = pd.Series(0.0, index=idx)
    r.iloc[:5] = [0.01, -0.02, 0.03, -0.01, 0.02]
    r.iloc[5] = -0.10  # a 10% fall from the running peak
    f = build_features(pd.DataFrame({"ret": r}))
    assert np.isnan(f["rv_5"].iloc[3])  # needs a full 5-day window
    assert f["rv_5"].iloc[4] == pytest.approx(np.mean(np.square([0.01, -0.02, 0.03, -0.01, 0.02])))
    peak = np.prod([1.01, 0.98, 1.03, 0.99, 1.02])
    assert f["dd_252"].iloc[5] == pytest.approx(0.9 * peak / peak - 1.0)
    assert "gk_1" not in f  # no OHLC supplied -> no range features


def test_garman_klass_by_hand():
    x = pd.DataFrame(
        {"ret": [0.0], "open": [100.0], "high": [103.0], "low": [99.0], "close": [102.0]},
        index=pd.to_datetime(["2024-01-02"]),
    )
    f = build_features(x)
    hl, co = np.log(103 / 99), np.log(102 / 100)
    assert f["gk_1"].iloc[0] == pytest.approx(0.5 * hl**2 - (2 * np.log(2) - 1) * co**2)
    assert f["pk_1"].iloc[0] == pytest.approx(hl**2 / (4 * np.log(2)))


def test_level_changes(inputs):
    f = _build(inputs)
    i = 30
    assert f["vix_chg_5"].iloc[i] == pytest.approx(
        np.log(inputs["vix"].iloc[i] / inputs["vix"].iloc[i - 5])
    )
    assert f["t10y3m_chg_22"].iloc[i] == pytest.approx(
        inputs["t10y3m"].iloc[i] - inputs["t10y3m"].iloc[i - 22]
    )


def test_missing_ret_raises():
    with pytest.raises(ValueError, match="'ret'"):
        build_features(pd.DataFrame({"x": [1.0]}))


# ---------- point-in-time (CLAUDE.md rule: every new feature gets this test) ----------
def test_all_features_are_point_in_time(inputs):
    f = _build(inputs)
    assert f.shape[1] >= 15  # guard: the test covers every family
    assert_point_in_time(_build, inputs, n_checks=30)


def test_treasury_spread_is_point_in_time_and_free_of_float_noise():
    days = trading_sessions("2024-01-02", "2024-12-31")
    rng = np.random.default_rng(3)
    raw = pd.DataFrame(
        {
            "ret": 0.0,
            "UST10Y": np.round(4 + np.cumsum(rng.normal(0, 0.05, len(days))), 2),
            "UST3M": np.round(5 + np.cumsum(rng.normal(0, 0.03, len(days))), 2),
        },
        index=days.rename("date"),
    )

    def spread_features(x):
        long = x[["UST10Y", "UST3M"]].reset_index().melt("date", var_name="security_id")
        inp = assemble_inputs(x["ret"], long, treasury_spreads=["T10Y3M"])
        return build_features(inp, diff_levels=["t10y3m"])[["t10y3m", "t10y3m_chg_22"]]

    assert_point_in_time(spread_features, raw, n_checks=30)
    # Session i holds the spread dated i-1, exactly as published (2 decimals): the truncation
    # test alone would not notice a value used on its own day.
    published = (raw["UST10Y"] - raw["UST3M"]).round(2).to_numpy()
    assert (spread_features(raw)["t10y3m"].to_numpy()[1:] == published[:-1]).all()


def test_label_is_flagged_as_lookahead(inputs):
    """The target must FAIL the truncation test: it is a label, never an input."""
    loss = lambda x: next_day_loss(x["ret"]).to_frame()  # noqa: E731
    assert check_point_in_time(loss, inputs)
    lab = next_day_loss(inputs["ret"])
    assert lab.iloc[0] == -inputs["ret"].iloc[1] and np.isnan(lab.iloc[-1])


# ---------- pipeline integration (offline: a hand-made feature snapshot) ----------
def _features_cfg(config_yaml):
    from alphalab.config import load_config

    config_yaml.write_text(
        config_yaml.read_text()
        + "portfolio: {name: p, weights: {AAA: 0.5, BBB: 0.5}}\n"
        + "features: {yahoo_levels: ['^VIX'], treasury_spreads: [T10Y3M], range_asset: AAA}\n"
    )
    return load_config(config_yaml)


def _save_series(cfg, values: dict, request: dict):
    """A hand-made feature snapshot: one value per session for every named series."""
    from alphalab.data.schema import check_series_schema
    from alphalab.data.store import RawSnapshotStore

    days = trading_sessions(cfg.start, cfg.end)
    series = pd.concat(
        [pd.DataFrame({"date": days, "security_id": k, "value": v}) for k, v in values.items()]
    ).astype({"security_id": "string", "value": "float64"})
    meta = {"provider": "features", "price_basis": "n/a", "sources": {"yahoo": {"via": "test"}}}
    store = RawSnapshotStore(cfg.data_dir)
    return store.save(series, meta, request, validate=check_series_schema)


def _vix_and_yields(cfg) -> dict:
    i = np.arange(len(trading_sessions(cfg.start, cfg.end)))
    return {"^VIX": 15.0 + i % 7, "UST10Y": 2 + i / 100, "UST3M": 2.0}


def test_build_writes_features_with_treasury_lag(config_yaml):
    from alphalab.pipeline import features_request, run_build, run_ingest

    cfg = _features_cfg(config_yaml)
    snap = run_ingest(cfg)
    days = trading_sessions(cfg.start, cfg.end)
    _save_series(cfg, _vix_and_yields(cfg), features_request(cfg))

    out = run_build(cfg, snap.snapshot_id)
    f = pd.read_parquet(out / "features_daily.parquet")
    assert {"rv_22", "gk_5", "dd_252", "vix", "vix_chg_5", "t10y3m", "t10y3m_chg_22"} <= set(
        f.columns
    )
    # The spread dated session i is i/100; with a one-session lag, session i sees (i-1)/100.
    pos = days.get_indexer(f.index)
    np.testing.assert_allclose(f["t10y3m"].to_numpy()[1:], (pos[1:] - 1) / 100)
    assert (f["vix"].to_numpy() == 15.0 + pos % 7).all()  # VIX: same day
    import json

    man = json.loads((out / "build_manifest.json").read_text())["features"]
    assert man["treasury_lag_sessions"] == 1 and man["n_complete_rows"] > 0


def test_tagged_build_never_touches_the_untagged_one(config_yaml):
    """The v1.0.0 folders must survive a second build of the same price snapshot."""
    from dataclasses import replace

    from alphalab.pipeline import (
        _processed_dir,
        _results_dir,
        features_request,
        run_build,
        run_ingest,
    )

    cfg = _features_cfg(config_yaml)
    snap = run_ingest(cfg)
    values = _vix_and_yields(cfg)
    _save_series(cfg, values, features_request(cfg))
    first = run_build(cfg)
    before = {p.name: p.read_bytes() for p in first.iterdir()}

    _save_series(cfg, {**values, "UST10Y": 9.0}, features_request(cfg))  # a newer snapshot
    tagged = replace(cfg, build_tag="treasury")
    second = run_build(tagged)
    assert second.name == f"{snap.snapshot_id}_treasury" == _processed_dir(tagged).name
    assert {p.name: p.read_bytes() for p in first.iterdir()} == before
    assert (pd.read_parquet(second / "features_daily.parquet")["t10y3m"].dropna() == 7.0).all()
    assert _results_dir(tagged, second) != _results_dir(cfg, first)
    for bad in ("a/b", "..", "", "With Space"):
        with pytest.raises(ValueError, match="build_tag"):
            replace(cfg, build_tag=bad)


def test_ingest_can_copy_stored_vix_and_leaves_other_series_behind(config_yaml, monkeypatch):
    """`alphalab ingest --levels-from`: VIX is copied bit for bit from an old snapshot, the
    yields are new, prices are untouched, and nothing is requested from Yahoo."""
    import alphalab.pipeline as pl
    from alphalab.cli import main
    from alphalab.data.store import RawSnapshotStore

    cfg = _features_cfg(config_yaml)
    pl.run_ingest(cfg)
    days = trading_sessions(cfg.start, cfg.end)
    vix = 20 * np.exp(np.random.default_rng(1).normal(0, 0.1, len(days)))
    period = {"start": cfg.start, "end": cfg.end}
    old = _save_series(cfg, {"^VIX": vix, "OLDSPREAD": 1.0}, {"kind": "old", **period})

    def no_yahoo(*a, **k):
        raise AssertionError("Yahoo must not be called")

    monkeypatch.setattr(pl, "YahooProvider", no_yahoo)
    yields = [
        pd.DataFrame({"date": days, "security_id": s, "value": v})
        for s, v in (("UST10Y", 3.0), ("UST3M", 1.0))
    ]
    monkeypatch.setattr(pl.TreasurySource, "fetch", lambda self, start, end: pd.concat(yields))
    store = RawSnapshotStore(cfg.data_dir)
    prices = store.list("synthetic")
    assert main(["ingest", "--config", str(config_yaml), "--levels-from", old.snapshot_id]) == 0
    assert store.list("synthetic") == prices
    new, man = store.load("features", store.latest("features", pl.features_request(cfg)))
    assert set(new["security_id"]) == {"^VIX", "UST10Y", "UST3M"}
    assert (new.loc[new["security_id"] == "^VIX", "value"].to_numpy() == vix).all()
    copied = man["provider"]["sources"]["yahoo"]
    assert copied["copied_from_snapshot"] == old.snapshot_id and copied["via"] == "test"

    other = _save_series(cfg, {"^VIX": 1.0}, {"start": "2019-01-01", "end": cfg.end})
    with pytest.raises(ValueError, match="not this config"):
        pl.run_ingest_features(cfg, levels_from=other.snapshot_id)
    empty = _save_series(cfg, {"OLDSPREAD": 2.0}, {"kind": "no vix", **period})
    with pytest.raises(ValueError, match="VIX"):
        pl.run_ingest_features(cfg, levels_from=empty.snapshot_id)


def test_ingest_refuses_vix_from_yahoo_before_any_download(config_yaml, monkeypatch, capsys):
    """Without --levels-from, VIX would come from Yahoo: stop, and do not ask Treasury either."""
    from alphalab.cli import main
    from alphalab.data.store import RawSnapshotStore

    def no_treasury(*a, **k):
        raise AssertionError("nothing may be downloaded")

    monkeypatch.setattr(TreasurySource, "fetch", no_treasury)
    cfg = _features_cfg(config_yaml)
    assert main(["ingest", "--config", str(config_yaml)]) == 2
    assert "Yahoo downloads are switched off" in capsys.readouterr().err
    assert RawSnapshotStore(cfg.data_dir).list("features") == []


def test_build_without_feature_snapshot_says_ingest(config_yaml):
    from alphalab.pipeline import run_build, run_ingest

    cfg = _features_cfg(config_yaml)
    with pytest.raises(FileNotFoundError, match="run ingest first"):
        run_build(cfg, run_ingest(cfg).snapshot_id)


def _cfg(**kw):
    from alphalab.config import Config, PortfolioConfig

    base = {"provider": "synthetic", "universe": ["A"], "start": "2020-01-01", "end": "2020-12-31"}
    return Config(**{**base, "portfolio": PortfolioConfig("p", {"A": 1.0}), **kw})


def test_features_need_portfolio():
    from alphalab.config import FeaturesConfig

    with pytest.raises(ValueError, match="need a portfolio"):
        _cfg(portfolio=None, features=FeaturesConfig())


def test_range_asset_must_be_in_universe():
    from alphalab.config import FeaturesConfig

    with pytest.raises(ValueError, match="not in universe"):
        _cfg(features=FeaturesConfig(range_asset="ZZZ"))


def test_treasury_settings_are_checked():
    from alphalab.config import FeaturesConfig

    with pytest.raises(ValueError, match=">= 1"):
        FeaturesConfig(treasury_lag_sessions=0)
    with pytest.raises(ValueError, match="BAA10Y"):
        FeaturesConfig(treasury_spreads=["BAA10Y"])


def test_configs_no_longer_accept_fred(config_yaml):
    from alphalab.config import load_config

    config_yaml.write_text(
        config_yaml.read_text()
        + "portfolio: {name: p, weights: {AAA: 1.0}}\nfeatures: {fred: [BAA10Y, T10Y3M]}\n"
    )
    with pytest.raises(ValueError, match="fred was removed"):
        load_config(config_yaml)


@pytest.mark.parametrize(
    "name", ["risk_p1_spy", "risk_p1_spy_rolling", "risk_p2_balanced", "risk_p3_xiu"]
)
def test_study_configs_use_the_treasury_and_their_own_folders(name):
    from pathlib import Path

    from alphalab.config import load_config

    cfg = load_config(Path(__file__).parents[1] / "configs" / f"{name}.yaml")
    assert cfg.features.treasury_spreads == ["T10Y3M"] and cfg.build_tag == "treasury"


def test_assemble_inputs_missing_series():
    ret = pd.Series(0.0, index=trading_sessions("2024-01-02", "2024-01-10"))
    empty = pd.DataFrame({"date": [], "security_id": [], "value": []})
    with pytest.raises(ValueError, match="not in snapshot"):
        assemble_inputs(ret, empty, yahoo_levels=["^VIX"])


def test_series_schema_checks():
    from alphalab.data.schema import SchemaError, check_series_schema

    good = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-02"] * 2), "security_id": ["A", "A"], "value": [1.0, 2.0]}
    )
    with pytest.raises(SchemaError, match="duplicate"):
        check_series_schema(good)
    with pytest.raises(SchemaError, match="missing"):
        check_series_schema(good.drop(columns="value"))


@pytest.mark.network
def test_live_treasury_yields():
    """`pytest -m network`: one month of two yields from the US Treasury's own site."""
    df = TreasurySource().fetch("2020-03-01", "2020-03-31")
    assert df.groupby("security_id").size().to_dict() == {"UST10Y": 22, "UST3M": 22}  # bond days
