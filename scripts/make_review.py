"""Step 2: draw 100 random examples -> data/review.csv for manual checking.

How to review: open data/review.csv and fill the `ok` column.
  empty / ok / 1      keep as is
  a category name     relabel to that category
  x / 0               drop the example
Editing the `label` column directly also works.
"""
import csv
import random
import sys

from common import DATA, read_jsonl

OUT = DATA / "review.csv"


def main():
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} already exists (it may hold your corrections). Use --force.")
    rows = read_jsonl(DATA / "raw.jsonl")
    sample = random.Random(42).sample(rows, 100)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:  # BOM: opens cleanly in Excel
        writer = csv.writer(f)
        writer.writerow(["text", "label", "ok"])
        writer.writerows([r["text"], r["label"], ""] for r in sample)
    print(f"wrote {len(sample)} rows to {OUT}")


if __name__ == "__main__":
    main()
