"""End-to-end: config -> ingest -> build, plus config guards and the block on Yahoo downloads."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphalab.cli import main
from alphalab.config import Config, PortfolioConfig, load_config
from alphalab.data.providers.yahoo import YahooDownloadBlocked
from alphalab.pipeline import run_build, run_ingest, run_ingest_features


def test_end_to_end_synthetic(config_yaml):
    cfg = load_config(config_yaml)
    info = run_ingest(cfg)
    out = run_build(cfg, info.snapshot_id)
    monthly = pd.read_parquet(out / "returns_monthly.parquet")
    assert list(monthly.columns) == ["AAA", "BBB"]
    assert monthly.index.max() == pd.Timestamp("2021-06-30")
    man = json.loads((out / "build_manifest.json").read_text())
    assert man["source_snapshot"] == info.snapshot_id and man["validation_errors"] == 0


def test_end_to_end_portfolio(config_yaml):
    text = config_yaml.read_text()
    config_yaml.write_text(text + "portfolio: {name: p, weights: {AAA: 0.7, BBB: 0.3}}\n")
    cfg = load_config(config_yaml)
    out = run_build(cfg, run_ingest(cfg).snapshot_id)
    port = pd.read_parquet(out / "portfolio_daily.parquet")
    daily = pd.read_parquet(out / "returns_daily.parquet").loc[port.index]
    # First day of each month starts at the target weights (monthly is the default rule).
    firsts = port.groupby(port.index.to_period("M")).head(1)
    assert (firsts["w_AAA"] == 0.7).all()
    assert port["ret"].iloc[0] == pytest.approx(
        0.7 * daily["AAA"].iloc[0] + 0.3 * daily["BBB"].iloc[0]
    )
    man = json.loads((out / "build_manifest.json").read_text())
    assert man["portfolio"]["rebalance"] == "monthly" and man["portfolio"]["n_days"] == len(port)


SHIPPED_CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


def test_configs_were_found():
    assert len(SHIPPED_CONFIGS) >= 5  # guard: an empty glob would silently test nothing


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.universe


def test_cli_runs(config_yaml, capsys):
    assert main(["ingest", "--config", str(config_yaml)]) == 0
    assert main(["build", "--config", str(config_yaml)]) == 0
    assert main(["snapshots", "--config", str(config_yaml)]) == 0
    assert "processed:" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"end": "2999-01-01"}, "past"),
        ({"start": "2021-01-01", "end": "2020-01-01"}, "before"),
        ({"universe": ["A", "a"]}, "duplicate"),
        ({"calendar": "NOPE"}, "unknown exchange calendar"),
        ({"portfolio": PortfolioConfig("p", {"B": 1.0})}, "not in universe"),
    ],
)
def test_config_guards(kwargs, msg):
    base = {"provider": "synthetic", "universe": ["A"], "start": "2020-01-01", "end": "2020-12-31"}
    with pytest.raises(ValueError, match=msg):
        Config(**{**base, **kwargs})


def test_ingest_refuses_yahoo_and_saves_nothing(config_yaml, capsys):
    """The real command line: a clear message, exit code 2, no snapshot folder."""
    text = config_yaml.read_text().replace("provider: synthetic", "provider: yahoo")
    config_yaml.write_text(text.replace("{seed: 1}", "{pause_seconds: 0}"))
    assert main(["ingest", "--config", str(config_yaml)]) == 2
    assert "Yahoo downloads are switched off" in capsys.readouterr().err
    assert not (load_config(config_yaml).data_dir / "raw").exists()


@pytest.mark.parametrize("path", SHIPPED_CONFIGS, ids=lambda p: p.name)
def test_no_shipped_config_downloads_from_yahoo(path, tmp_path):
    """Every config in the repository either has no Yahoo data or is refused, VIX included."""
    cfg = replace(load_config(path), data_dir=tmp_path)
    if cfg.provider == "yahoo":
        with pytest.raises(YahooDownloadBlocked):
            run_ingest(cfg)
    if cfg.features is not None and cfg.features.yahoo_levels:
        with pytest.raises(YahooDownloadBlocked):
            run_ingest_features(cfg)
    assert list(tmp_path.iterdir()) == []
