import pandas as pd

def add_trip_count(df: pd.DataFrame, id_col: str = 'persid', out_col: str = 'trip_count') -> pd.DataFrame:
    counts = df.groupby(id_col).size().reset_index(name=out_col)
    return df.merge(counts, on=id_col, how='left')

