from __future__ import annotations

import hashlib

import pandas as pd


def make_location_id(country: str, geolocation_name: str) -> str:
    key = f"{country}::{geolocation_name}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def parse_quarter(quarter_label: str) -> pd.Timestamp:
    year_str, q_str = quarter_label.split("-Q")
    month = {1: 1, 2: 4, 3: 7, 4: 10}[int(q_str)]
    return pd.Timestamp(year=int(year_str), month=month, day=1)
