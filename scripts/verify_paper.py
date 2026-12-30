"""Check the accompanying paper, its transcribed tables and training indices offline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from statistics import fmean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dynspr import object10, reference_slots, schedule_hash  # noqa: E402


def check(value, expected, field):
    if value != expected:
        raise ValueError(f"{field}: expected {expected!r}, found {value!r}")


def main():
    paper = ROOT / "paper"
    tables = json.loads((paper / "tables.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((paper / tables["source"]).read_bytes()).hexdigest()
    check(digest, tables["sha256"], "PDF SHA-256")
    print(f"Paper SHA-256  {digest}")
    for n in range(1, 8):
        if not tables.get(f"table_{n}"):
            raise ValueError(f"Missing Table {n}")
    protocol = object10()
    check(protocol.steps_per_task, tables["protocol"]["updates_per_stage"], "Stage length")
    check(len(protocol.task_order), tables["protocol"]["stages"], "Task count")
    t1, t2, t3, t4, t5 = (tables[f"table_{i}"] for i in range(1, 6))
    check([t1[key] for key in t3["columns"]], t3["No Replay"], "Tables 1 and 3")
    check(t2["Constrained-w5"][2], None, "Infeasible cell")
    for name in ("PANR-w3-b200", "Random ER-b200", "Random ER-b300"):
        row = t4[name]
        method, budget = name.rsplit("-b", 1)
        check(row[0], t2[method][t2["budgets"].index(int(budget))], name)
        check(fmean(row[:4]), row[4], f"{name} mean")
        check(round(pstdev(row[:4]), 2), row[5], f"{name} population SD")
        if name in t3:
            check(row[0], t3[name][0], f"{name} seen success")
        print(f"Object-10  {name:<15} {row[4]:.1f} +/- {row[5]:.2f}%")
    for name in ("PANR-w3-b200", "Random ER-b200", "Random ER-b300"):
        check(t5[name][0] - t5["No Replay"][0], t5[name][2], f"Spatial {name}")
    check(
        round(
            tables["table_7"]["storage_per_100_records_MB"][0]
            / tables["table_7"]["storage_per_100_records_MB"][1],
            1,
        ),
        24.8,
        "Storage ratio",
    )
    expected = {
        ("dynspr", 200): "6d51468a11338768b621edf905fd1b79f3fdc52c50d4836fcb49eca4edfdf909",
        ("random-er", 200): "12a1947ee16e09d0b895bac01a39055b102529c608e356bb148c954e24593768",
        ("random-er", 300): "19f589dc4f683ca2a0a819413cff8e8dc83cd97839f11614ca14747accd1d707",
    }
    for (method, budget), fingerprint in expected.items():
        slots = reference_slots(method, budget=budget)
        check(len(slots), budget, method)
        check(schedule_hash(slots), fingerprint, f"{method} ordered indices")
        print(f"Schedule   {method:<15} {budget} slots, {len({s.index for s in slots})} rows")
    print("OK  PDF identity, table arithmetic and ordered replay schedules")


if __name__ == "__main__":
    main()
