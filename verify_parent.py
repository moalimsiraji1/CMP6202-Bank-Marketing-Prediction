"""Reproduce parent membership and reduced-count verification."""
import argparse
from collections import Counter
from pathlib import Path
import pandas as pd
from verify_source import groups

def read(path):
    df = pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False)
    df = df.rename(columns={"day_of_week": "day"})
    return df.replace({"NaN": "unknown", "": "unknown"})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("sample", type=Path)
    args = parser.parse_args()
    parent, sample = read(args.parent), read(args.sample)
    assert len(parent) == 45211 and len(sample) == 4521
    assert set(parent.columns) == set(sample.columns) and len(sample.columns) == 17
    parent_counts = Counter(parent[sample.columns].itertuples(index=False, name=None))
    sample_counts = Counter(sample.itertuples(index=False, name=None))
    assert not (sample_counts - parent_counts), "Sample contains unmatched parent records"
    for col in ("age", "balance", "duration"):
        sample[col] = pd.to_numeric(sample[col], errors="raise")
    expected = pd.read_csv(Path(__file__).with_name("grouped_bank_data.csv"))
    actual = groups(sample)
    cols = list(expected.columns)
    pd.testing.assert_frame_equal(actual[cols].sort_values(cols[:-1]).reset_index(drop=True), expected.sort_values(cols[:-1]).reset_index(drop=True))
    expanded = pd.read_csv(Path(__file__).with_name("bank_model_data.csv")).groupby(cols[:-1]).size().rename("count").reset_index()
    pd.testing.assert_frame_equal(actual[cols].sort_values(cols[:-1]).reset_index(drop=True), expanded[cols].sort_values(cols[:-1]).reset_index(drop=True))
    print("PASS: 4,521 sample rows found in parent; all 321 reduced groups match.")
    print("This does not prove identity with the separate official sample ZIP.")
