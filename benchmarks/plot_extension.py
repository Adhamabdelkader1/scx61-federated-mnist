"""Our extension - draw docs/extension_noniid.png from benchmarks/extension_results.csv."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CSV_PATH = REPO / "benchmarks" / "extension_results.csv"
OUT = REPO / "docs" / "extension_noniid.png"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not CSV_PATH.exists():
        print(f"{CSV_PATH} not found. Run: make extension")
        return 0
    rows = [r for r in csv.DictReader(CSV_PATH.open()) if r.get("accuracy")]
    if not rows:
        print("no rows in extension_results.csv yet. Run: make extension")
        return 0

    rows.sort(key=lambda r: -int(r["classes_per_client"]))
    k = [int(r["classes_per_client"]) for r in rows]
    acc = [float(r["accuracy"]) * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k, acc, "o-", color="#d62728")
    for x, y in zip(k, acc):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("digit classes each client holds  (10 = IID-ish, 2 = pathological)")
    ax.set_ylabel("federated test accuracy (%)")
    ax.set_title("Our extension: accuracy vs non-IID severity")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
