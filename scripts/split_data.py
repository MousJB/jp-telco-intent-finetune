"""Step 3: apply review.csv corrections, then stratified train/test split."""
import csv

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from common import DATA, LABELS, read_jsonl, write_jsonl

TEST_SIZE = 100
KEEP = {"", "ok", "o", "1", "yes", "y", "○"}
DROP = {"x", "0", "ng", "no", "n", "×"}


def apply_review(rows, review):
    """rows: [{text,label}], review: [{text,label,ok}] -> (rows, n_relabelled, n_dropped)."""
    by_text = {r["text"]: r for r in review}
    out, relabelled, dropped = [], 0, 0
    for row in rows:
        fix = by_text.get(row["text"])
        label = row["label"]
        if fix:
            ok = (fix.get("ok") or "").strip()
            if ok.lower() in DROP:
                dropped += 1
                continue
            if ok in LABELS:
                label = ok
            elif ok.lower() in KEEP:
                label = fix["label"].strip()
            else:
                raise ValueError(f"unknown value in ok column: {ok!r} for {row['text']!r}")
            if label not in LABELS:
                raise ValueError(f"unknown label: {label!r} for {row['text']!r}")
        relabelled += label != row["label"]
        out.append({"text": row["text"], "label": label})
    return out, relabelled, dropped


def load_review():
    path = DATA / "review.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows, relabelled, dropped = apply_review(read_jsonl(DATA / "raw.jsonl"), load_review())
    print(f"corrections: {relabelled} relabelled, {dropped} dropped")
    train, test = train_test_split(
        rows, test_size=TEST_SIZE, random_state=42, stratify=[r["label"] for r in rows])
    write_jsonl(DATA / "train.jsonl", train)
    write_jsonl(DATA / "test.jsonl", test)
    manual = DATA / "test_manual.jsonl"
    if not manual.exists():
        manual.write_text("", encoding="utf-8")

    # Leakage check: how close is each test message to its nearest training message?
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3))
    x_train = vec.fit_transform([r["text"] for r in train])
    x_test = vec.transform([r["text"] for r in test])
    best = np.asarray((x_test @ x_train.T).todense()).max(axis=1)
    print(f"train={len(train)} test={len(test)}")
    print(f"nearest-train cosine similarity: median {np.median(best):.2f}, "
          f"max {best.max():.2f}, >0.8: {(best > 0.8).sum()}")


if __name__ == "__main__":
    main()
