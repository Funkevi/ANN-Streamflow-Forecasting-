"""Catchment facts from CAMELS (Addor et al. 2017, CC BY 4.0, doi:10.5065/D6MW2F4D)."""

from __future__ import annotations

import io

import pandas as pd

from ..paths import CACHE
from .http import cached

BASE = "https://zenodo.org/records/15529996/files/"
TABLES = ("name", "topo", "clim", "soil", "vege", "geol", "hydro")


def attributes() -> pd.DataFrame:
    """One row per CAMELS catchment, indexed by USGS gauge number."""
    frames = []
    for table in TABLES:
        file = f"camels_{table}.txt"
        raw = cached(CACHE / "camels" / file, BASE + file)
        frames.append(pd.read_csv(io.BytesIO(raw), sep=";", dtype={"gauge_id": str}).set_index("gauge_id"))
    return pd.concat(frames, axis=1)
