"""Aggregate VISTA trip records by person."""

import pandas as pd


def add_trip_count(
    df: pd.DataFrame, id_col: str = "persid", out_col: str = "trip_count"
) -> pd.DataFrame:
    counts = df.groupby(id_col).size().reset_index(name=out_col)
    return df.merge(counts, on=id_col, how="left")


def primary_mode(modes: pd.Series) -> str:
    # Preserve pandas' sorted tie break, independently of the order of a person's trips.
    most_frequent = modes.mode()
    return most_frequent.iloc[0] if not most_frequent.empty else "Car"


def person_profiles(trips: pd.DataFrame) -> pd.DataFrame:
    """One demographic record and one set of trip totals per survey participant."""
    return trips.groupby("persid", as_index=False).agg(
        hhsize=("hhsize", "first"),
        totalvehs=("totalvehs", "first"),
        veh_per_capita=("veh_per_capita", "first"),
        sex=("sex", "first"),
        agegroup=("agegroup", "first"),
        carlicence=("carlicence", "first"),
        anywork=("anywork", "first"),
        num_trips=("tripid", "count"),
        avg_distance=("cumdist", "mean"),
        total_distance=("cumdist", "sum"),
        avg_travtime=("travtime", "mean"),
        primary_mode=("travel_mode", primary_mode),
    )
