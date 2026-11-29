"""Step 5: baseline + 2 few-shot LLMs + BERT predictions -> reports/.

LLM predictions are cached in reports/preds_<name>.jsonl: rerunning only calls the
API for messages that were never classified (for instance a newly filled test_manual).
"""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline  # noqa: E402

import cost_tracker  # noqa: E402
from common import DATA, LABELS, REPORTS, ROOT, read_jsonl, write_jsonl  # noqa: E402
from llm import LLMError, chat  # noqa: E402

LLMS = {"qwen": "qwen/qwen3.7-flash", "deepseek": "deepseek/deepseek-v4-flash",
        "gpt": "openai/gpt-6-luna"}
NAMES = {"baseline": "TF-IDF + LogReg", "bert": "BERT fine-tuned",
         "qwen": "Qwen3.7 Flash (few-shot)", "deepseek": "DeepSeek V4 Flash (few-shot)",
         "gpt": "GPT-6 Luna (few-shot)"}
SPLITS = ("test", "test_manual")
JPY_PER_USD = 150.0  # fixed assumption, change here
INVALID = "(invalid)"


def parse_label(text):
    """Map a model answer to a category; the earliest category mentioned wins."""
    hits = [(text.find(l), l) for l in LABELS if l in text]
    return min(hits)[1] if hits else INVALID


def few_shot_prefix(train):
    """One training example per category (median length, so neither trivial nor huge)."""
    shots = []
    for label in LABELS:
        texts = sorted((r["text"] for r in train if r["label"] == label), key=len)
        shots.append(f"{texts[len(texts) // 2]}\n=> {label}")
    return ("携帯電話会社への問い合わせを次のどれか1つに分類し、カテゴリ名だけを出力してください。\n"
            + "、".join(LABELS) + "\n\n例:\n" + "\n".join(shots))


def run_baseline(train, splits):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True),
        LogisticRegression(max_iter=2000),
    )
    model.fit([r["text"] for r in train], [r["label"] for r in train])
    out = []
    for split, rows in splits.items():
        for r in rows:
            start = time.perf_counter()
            pred = model.predict([r["text"]])[0]
            out.append({"split": split, "text": r["text"], "label": r["label"],
                        "pred": str(pred), "latency_s": round(time.perf_counter() - start, 5)})
    write_jsonl(REPORTS / "preds_baseline.jsonl", out)
    return out


def run_llm(key, prefix, splits):
    path = REPORTS / f"preds_{key}.jsonl"
    cache = {r["text"]: r for r in read_jsonl(path)}
    out = []
    for split, rows in splits.items():
        for i, r in enumerate(rows, 1):
            row = cache.get(r["text"])
            if row is None:
                messages = [{"role": "system", "content": prefix},
                            {"role": "user", "content": f"{r['text']}\n=>"}]
                before = cost_tracker.total_usd()
                try:
                    answer, latency = chat(LLMS[key], messages, step="evaluate", max_tokens=16)
                except LLMError as exc:
                    raise SystemExit(f"{exc}\n(cached predictions are kept, rerun to resume)")
                row = {"text": r["text"], "raw": answer, "pred": parse_label(answer),
                       "latency_s": round(latency, 3),
                       "cost_usd": cost_tracker.total_usd() - before}
                cache[r["text"]] = row
            row.update(split=split, label=r["label"])  # labels may have been corrected
            out.append(row)
            write_jsonl(path, out + [v for t, v in cache.items() if t not in {o["text"] for o in out}])
            if i % 25 == 0:
                print(f"  {key} {split}: {i}/{len(rows)}", flush=True)
    write_jsonl(path, out)
    return out


def metrics(rows):
    y = [r["label"] for r in rows]
    p = [r["pred"] for r in rows]
    lat = np.array([r["latency_s"] for r in rows]) * 1000
    return {
        "n": len(rows),
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, labels=LABELS, average="macro", zero_division=0),
        "f1_per_label": dict(zip(LABELS, f1_score(y, p, labels=LABELS, average=None,
                                                  zero_division=0).tolist())),
        "cost_jpy_per_1000": float(np.mean([r.get("cost_usd", 0.0) for r in rows])
                                   * 1000 * JPY_PER_USD),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "invalid": sum(x == INVALID for x in p),
    }


def plot_confusion(key, split, rows):
    matrix = confusion_matrix([r["label"] for r in rows], [r["pred"] for r in rows], labels=LABELS)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45, values_format="d")
    ax.set_title(f"{NAMES[key]} — {split}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    suffix = "" if split == "test" else "_manual"
    fig.savefig(REPORTS / f"confusion_{key}{suffix}.png", dpi=110)
    plt.close(fig)


def markdown(results):
    lines = ["# Results", ""]
    for split in SPLITS:
        title = "Held-out synthetic test set" if split == "test" else "Hand-written test set"
        lines += [f"## {title} (`{split}`)", ""]
        if split not in results:
            lines += ["_Not evaluated yet: `data/test_manual.jsonl` is empty._", ""]
            continue
        res = results[split]
        lines += [f"n = {next(iter(res.values()))['n']} messages", "",
                  "| Approach | Accuracy | Macro F1 | Cost / 1,000 msgs (JPY) | p50 | p95 |",
                  "|---|---|---|---|---|---|"]
        for key, m in res.items():
            lines.append(f"| {NAMES[key]} | {m['accuracy']:.1%} | {m['macro_f1']:.3f} "
                         f"| {m['cost_jpy_per_1000']:.2f} | {m['latency_p50_ms']:.0f} ms "
                         f"| {m['latency_p95_ms']:.0f} ms |")
        lines += ["", "### F1 per category", "",
                  "| Category | " + " | ".join(NAMES[k] for k in res) + " |",
                  "|---|" + "---|" * len(res)]
        for label in LABELS:
            lines.append(f"| {label} | " + " | ".join(
                f"{m['f1_per_label'][label]:.2f}" for m in res.values()) + " |")
        suffix = "" if split == "test" else "_manual"
        lines += ["", "### Confusion matrices", ""]
        lines += [f"![{NAMES[k]}](confusion_{k}{suffix}.png)" for k in res]
        bad = {NAMES[k]: m["invalid"] for k, m in res.items() if m["invalid"]}
        if bad:
            lines += ["", f"Unparseable answers (counted as errors): {bad}"]
        lines.append("")
    lines += ["## How to read cost and latency", "",
              f"- LLM cost is the amount billed by OpenRouter, converted at {JPY_PER_USD:.0f} JPY/USD.",
              "- Local models have no per-call fee; hardware and electricity are not included.",
              "- LLM latency was measured sequentially (one request after another), end to end through the OpenRouter API, from Japan, network included.",
              "- Local latency is one message at a time (BERT on a GTX 1650 with weights saved in fp16 and run in fp32, baseline on CPU).", ""]
    analysis = REPORTS / "error_analysis.md"
    if analysis.exists():
        lines.append(analysis.read_text(encoding="utf-8"))
    return "\n".join(lines)


def main():
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
    train = read_jsonl(DATA / "train.jsonl")
    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in SPLITS}
    splits = {s: rows for s, rows in splits.items() if rows}

    preds = {"baseline": run_baseline(train, splits)}
    bert = {(r["split"], r["text"]): r for r in read_jsonl(REPORTS / "preds_bert.jsonl")}
    if all((s, r["text"]) in bert for s, rows in splits.items() for r in rows):
        preds["bert"] = [{**bert[s, r["text"]], "label": r["label"]}
                         for s, rows in splits.items() for r in rows]
    else:
        print("WARNING: preds_bert.jsonl is missing messages; "
              "run finetune_bert.py --predict-only. BERT left out.")
    prefix = few_shot_prefix(train)
    for key in LLMS:
        preds[key] = run_llm(key, prefix, splits)

    results = {}
    for split in splits:
        for key, rows in preds.items():
            sub = [r for r in rows if r["split"] == split]
            results.setdefault(split, {})[key] = metrics(sub)
            plot_confusion(key, split, sub)

    (REPORTS / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    (REPORTS / "results.md").write_text(markdown(results), encoding="utf-8", newline="\n")

    # Precomputed data for the static demo.
    messages = []
    for split, rows in splits.items():
        for r in rows:
            messages.append({
                "split": split, "text": r["text"], "label": r["label"],
                "preds": {k: next(x["pred"] for x in v
                                  if x["split"] == split and x["text"] == r["text"])
                          for k, v in preds.items()},
            })
    web = ROOT / "web" / "data"
    web.mkdir(parents=True, exist_ok=True)
    (web / "results.json").write_text(json.dumps(
        {"labels": LABELS, "names": {k: NAMES[k] for k in preds},
         "results": results, "messages": messages},
        ensure_ascii=False), encoding="utf-8", newline="\n")

    for split, res in results.items():
        for key, m in res.items():
            print(f"{split:12} {NAMES[key]:30} acc {m['accuracy']:.3f}  f1 {m['macro_f1']:.3f}  "
                  f"¥{m['cost_jpy_per_1000']:.2f}/1k  p50 {m['latency_p50_ms']:.0f}ms "
                  f"p95 {m['latency_p95_ms']:.0f}ms  invalid {m['invalid']}")
    cost_tracker.summary("evaluate")


if __name__ == "__main__":
    main()
