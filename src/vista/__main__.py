import argparse
import os

from .pipeline import ROOT, STAGES, execute
from .snapshot import Rejected


def main():
    parser = argparse.ArgumentParser(description="Build or recover one local VISTA snapshot")
    parser.add_argument("action", choices=(*STAGES, "run", "restore"))
    parser.add_argument("--folder", default=ROOT / "datasets")
    parser.add_argument("--release", default=os.environ.get("VISTA_RELEASE", ""))
    parser.add_argument("--batch-id", help="Pin input bytes, or select an archived batch for restore")
    parser.add_argument("--build-id", help="Pin a specific build for check, publish, restore or summary")
    parser.add_argument("--rebuild", action="store_true", help="Force a new isolated dbt build")
    args = parser.parse_args()
    try:
        execute(**vars(args))
    except Rejected as exc:
        parser.exit(1, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()
