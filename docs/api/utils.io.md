# utils.io

Directory helpers for ensuring output folders exist.

## Functions

### ensure_dir(path: str) -> str
**Description**: Create the directory if it does not exist and return the path.

**Parameters**:
- `path` (str): Directory path

**Returns**:
- `str`: The same path string

**Example**:
```python
from utils.io import ensure_dir

out = ensure_dir("results")
# ensures ./results exists
```

### get_results_dir(name: str) -> str
**Description**: Convenience wrapper around `ensure_dir`.

**Parameters**:
- `name` (str): Directory name

**Returns**:
- `str`: The created/ensured directory path

**Example**:
```python
from utils.io import get_results_dir

results = get_results_dir("model_results")
```