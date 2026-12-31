import pandas as pd

from utils.aggregations import person_profiles, primary_mode


def test_profile_keeps_one_row_per_person_and_counts_recorded_trips():
    trips = pd.DataFrame({
        "persid": [2, 1, 2],
        "tripid": ["a", "b", "c"],
        "cumdist": [1.0, 3.0, 5.0],
        "travtime": [10.0, 20.0, 30.0],
        "travel_mode": ["Walking", "Cycling", "Car"],
        "hhsize": [3, 2, 3],
        "totalvehs": [1, 0, 1],
        "veh_per_capita": [1 / 3, 0, 1 / 3],
        "sex": ["A", "B", "A"],
        "agegroup": ["A", "B", "A"],
        "carlicence": ["Yes", "No", "Yes"],
        "anywork": ["Yes", "No", "Yes"],
    })
    profiles = person_profiles(trips).set_index("persid")
    assert profiles.index.tolist() == [1, 2]
    assert profiles.num_trips.tolist() == [1, 2]
    assert profiles.loc[2, "total_distance"] == 6
    assert profiles.loc[2, "avg_distance"] == 3
    assert profiles.loc[2, "avg_travtime"] == 20
    assert profiles.loc[2, "primary_mode"] == "Car"


def test_missing_modes_use_the_original_fallback():
    assert primary_mode(pd.Series([None, None], dtype=object)) == "Car"
