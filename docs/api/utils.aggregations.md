# utils.aggregations

Aggregation utilities for derived features.

## Functions

### add_trip_count(df: pd.DataFrame, id_col: str = 'persid', out_col: str = 'trip_count') -> pd.DataFrame
**Description**: Compute the number of trips per `id_col` and merge back as `out_col`.

**Parameters**:
- `df` (pd.DataFrame): Input DataFrame
- `id_col` (str): Identifier column (default: `persid`)
- `out_col` (str): Output column name (default: `trip_count`)

**Returns**:
- `pd.DataFrame`: DataFrame with `out_col` appended

**Example**:
```python
import pandas as pd
from utils.aggregations import add_trip_count

df = pd.DataFrame({"persid": ["p1","p1","p2"], "tripid": [1,2,3]})
with_counts = add_trip_count(df)
# with_counts has a 'trip_count' column: p1=2, p2=1
```