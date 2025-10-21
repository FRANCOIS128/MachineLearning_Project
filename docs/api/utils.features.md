# utils.features

Feature engineering helpers for travel mode analysis.

## Functions

### categorize_mode(mode)
**Description**: Map raw mode strings to canonical categories: Car, Public Transport, Walking, Cycling, Other.

**Parameters**:
- `mode` (Any): Raw mode value

**Returns**:
- `str`: Canonical mode label

**Example**:
```python
from utils.features import categorize_mode

assert categorize_mode("Car driver") == "Car"
assert categorize_mode("train") == "Public Transport"
```

### categorize_time(hour)
**Description**: Bucket an hour-of-day into MorningPeak (6–9), EveningPeak (16–19), or OffPeak.

**Parameters**:
- `hour` (int|float|None)

**Returns**:
- `str`: Time period label

**Example**:
```python
from utils.features import categorize_time

assert categorize_time(8) == "MorningPeak"
assert categorize_time(18) == "EveningPeak"
assert categorize_time(2) == "OffPeak"
```

### add_vehicle_per_capita(df)
**Description**: Add `veh_per_capita = totalvehs / hhsize` (avoids division by zero) when both columns exist.

**Parameters**:
- `df` (pd.DataFrame)

**Returns**:
- `pd.DataFrame`: DataFrame with `veh_per_capita` added (if possible)

**Example**:
```python
import pandas as pd
from utils.features import add_vehicle_per_capita

df = pd.DataFrame({"hhsize": [2, 4], "totalvehs": [1, 2]})
df = add_vehicle_per_capita(df)
assert "veh_per_capita" in df
```