"""Read a complete, immutable set of CSV bytes. Keep values as text until staging."""
import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from psycopg import sql
from psycopg.types.json import Jsonb

KEYS = dict(household="hhid", person="persid", trips="tripid", stops="stopid",
            journey_to_work="jtwid", journey_to_education="jteid")
JOURNEY = "hhid persid start_stopid end_stopid main_journey_mode journey_weight"
REQUIRED = {
    "household": "hhid surveyperiod hhsize totalvehs hhinc_group dwelltype owndwell homeregion_asgs daytype",
    "person": "hhid persid sex agegroup relationship carlicence anywork",
    "trips": ("hhid persid tripid tripno starthour origpurp1 destpurp1 trippurp origlga destlga "
              "cumdist linkmode trippoststratweight homeregion_asgs daytype"),
    "stops": "hhid persid tripid stopid stopno mainmode",
    "journey_to_work": "jtwid " + JOURNEY,
    "journey_to_education": "jteid " + JOURNEY,
}


class Rejected(Exception):
    """Safe diagnostic without respondent values, paths or SQL parameters."""


@dataclass
class Snapshot:
    folder: Path
    release: str = ""
    batch_id: str = ""
    content: dict = field(default_factory=dict, repr=False)
    hashes: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def discover(self):
        if not self.release:
            releases = {p.stem.split("_vista_", 1)[1] for p in self.folder.glob("*_vista_*.csv")}
            if len(releases) != 1:
                raise Rejected("Expected one release. Specify --release for multiple snapshots")
            self.release = releases.pop()
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", self.release):
            raise Rejected("Invalid release name")
        for name in KEYS:
            path = self.folder / f"{name}_vista_{self.release}.csv"
            if not path.is_file():
                raise Rejected(f"{name}: missing CSV for this release")
            self.content[name] = path.read_bytes()
            self.hashes[name] = hashlib.sha256(self.content[name]).hexdigest()
        manifest = self.release + "".join(f"|{k}={v}" for k, v in sorted(self.hashes.items()))
        self.batch_id = hashlib.sha256(manifest.encode()).hexdigest()

    def rows(self, name):
        stream = io.TextIOWrapper(io.BytesIO(self.content[name]), encoding="utf-8-sig", newline="")
        reader = csv.reader(stream, strict=True)
        header = [s.strip().lower() for s in next(reader, [])]
        missing = set(REQUIRED[name].split()).difference(header)
        if missing:
            raise Rejected(f"{name}: missing columns {', '.join(sorted(missing))}")
        if "" in header or len(set(header)) != len(header):
            raise Rejected(f"{name}: empty or duplicate header")
        seen = set()
        self.counts[name] = 0
        for values in reader:
            self.counts[name] += 1
            if len(values) != len(header):
                raise Rejected(f"{name}: wrong field count")
            row = dict(zip(header, values))
            key = row[KEYS[name]].strip()
            if key.lower() in {"", "missing", "null"} or key in seen:
                raise Rejected(f"{name}: empty or duplicate {KEYS[name]}")
            seen.add(key)
            if name == "household" and not self.matches_period(row["surveyperiod"]):
                raise Rejected("household: surveyperiod disagrees with release")
            yield row
        if not seen:
            raise Rejected(f"{name}: empty file")

    def matches_period(self, value):
        # VISTA's YYYY_YYYY filenames use YYYY-YY in the household surveyperiod.
        period = self.release.replace("_", "-")
        valid = {period}
        if re.fullmatch(r"\d{4}-\d{4}", period):
            valid.add(period[:5] + period[-2:])
        return value.strip().replace("_", "-") in valid

    def validate(self):
        for name in KEYS:
            for _ in self.rows(name):
                pass

    def load(self, conn, attempt):
        """COPY all six sources in one transaction. The caller owns commit/rollback."""
        if conn.execute("select 1 from audit.snapshots where batch_id=%s", (self.batch_id,)).fetchone():
            return False
        conn.execute("insert into audit.snapshots values (%s,%s,%s)",
                     (self.batch_id, self.release, attempt))
        with conn.cursor() as cursor:
            for name in KEYS:
                query = sql.SQL("copy raw.{} (batch_id,payload) from stdin").format(sql.Identifier(name))
                with cursor.copy(query) as stream:
                    for row in self.rows(name):
                        stream.write_row((self.batch_id, Jsonb(row)))
                if cursor.rowcount != self.counts[name]:
                    raise Rejected(f"{name}: COPY row count mismatch")
        return True
