"""US Treasury daily par yield curve, downloaded from Treasury's own website.

No API key is needed. Used for one market-stress feature, the term spread:
    T10Y3M  10-year minus 3-month Treasury yield (%)

The snapshot keeps the two yields as published (``UST10Y``, ``UST3M``); the spread itself is
computed at build time (``features.assemble_inputs``). It replaced FRED's series of the same
name on 2026-12-24, because FRED's terms do not allow its data to be used to train machine
learning models (docs/DATA.md; RESEARCH_DESIGN Deviation 11).

Timing: a day's yields are computed from quotations taken at about 3:30 pm New York time and
published after that. Features never assume that day d's value is known on day d: they use it
from the next session on (``features.treasury_lag_sessions``); see docs/METHODOLOGY.md §7.
"""

from __future__ import annotations

import io
import logging
import time
import urllib.request

import pandas as pd

from alphalab.data.schema import SERIES_COLUMNS

log = logging.getLogger(__name__)
TREASURY_CSV_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
FIRST_YEAR = 1990  # the published curve starts on 1990-01-02
YIELDS = {"UST3M": "3 Mo", "UST10Y": "10 Yr"}  # series name here -> Treasury's column
SPREADS = {"T10Y3M": ("UST10Y", "UST3M")}  # spread -> (long yield, short yield)


def parse_treasury_csv(text: str) -> pd.DataFrame:
    """One year's Treasury CSV -> long series frame. Pure function, so it is testable offline.

    An empty cell (a maturity not quoted that day) is dropped, never filled.
    """
    raw = pd.read_csv(io.StringIO(text))
    missing = sorted({"Date", *YIELDS.values()} - set(raw.columns))
    if missing:
        raise ValueError(f"Treasury response has no column {missing}: {list(raw.columns)}")
    dates = pd.to_datetime(raw["Date"], format="%m/%d/%Y").astype("datetime64[ns]")
    parts = [
        pd.DataFrame(
            {
                "date": dates,
                "security_id": pd.Series(name, index=raw.index, dtype="string"),
                "value": raw[column].astype("float64"),
            }
        )
        for name, column in YIELDS.items()
    ]
    out = pd.concat(parts, ignore_index=True).dropna(subset=["value"])
    return out.sort_values(["security_id", "date"], ignore_index=True)[SERIES_COLUMNS]


class TreasurySource:
    name = "treasury"

    def __init__(self, pause_seconds: float = 0.5, timeout: float = 30.0, max_retries: int = 2):
        self.pause_seconds = pause_seconds
        self.timeout = timeout
        self.max_retries = max_retries

    def fetch(self, start: str, end: str) -> pd.DataFrame:
        """Both yields for every published day from ``start`` to ``end`` (inclusive).

        The site serves one file per calendar year. A year without rows is an error, so a
        failed download can never become a silent gap in the history.
        """
        first, last = pd.Timestamp(start), pd.Timestamp(end)
        if first.year < FIRST_YEAR:
            raise ValueError(f"Treasury par yields start in {FIRST_YEAR}, not {first.year}")
        frames = []
        for year in range(first.year, last.year + 1):
            df = parse_treasury_csv(self._download(TREASURY_CSV_URL.format(year=year)))
            if df.empty:
                raise RuntimeError(f"Treasury returned no yields for {year}; nothing saved")
            frames.append(df)
            time.sleep(self.pause_seconds)
        out = pd.concat(frames, ignore_index=True)
        out = out[out["date"].between(first, last)]
        return out.sort_values(["security_id", "date"], ignore_index=True)

    def _download(self, url: str) -> str:
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                    return resp.read().decode()
            except OSError as exc:  # URLError, HTTPError and timeouts are all OSErrors
                log.warning("treasury attempt %d failed: %s", attempt + 1, exc)
                if attempt == self.max_retries:
                    raise
                time.sleep(self.pause_seconds * (attempt + 1))
        raise AssertionError("unreachable")

    def metadata(self) -> dict:
        return {
            "source": "US Treasury, daily par yield curve",
            "endpoint": TREASURY_CSV_URL.split("/{year}")[0],
            "columns": YIELDS,
            "vintage": "latest",
        }
