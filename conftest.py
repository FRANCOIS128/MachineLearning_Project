import sys
from pathlib import Path

# Ensure the repository root is importable so `import src.travel_mode` works.
sys.path.insert(0, str(Path(__file__).resolve().parent))
