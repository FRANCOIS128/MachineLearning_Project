import os

def ensure_dir(path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(path)
    return path

def get_results_dir(name: str) -> str:
    return ensure_dir(name)

