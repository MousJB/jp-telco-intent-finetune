"""Step 1: generate synthetic customer messages -> data/raw.jsonl.

The generator model is deliberately different from the two LLMs evaluated later.
Resumable: categories already at the target are skipped.
"""
import argparse
import random
import re
import unicodedata

import cost_tracker
from common import DATA, LABELS, read_jsonl, write_jsonl
from llm import LLMError, chat

PER_LABEL = 75
BATCH = 25
# Free first; a very cheap model (not one of the evaluated ones) as fallback.
GENERATORS = ["google/gemma-4-26b-a4b-it:free", "google/gemma-4-26b-a4b-it"]
OUT = DATA / "raw.jsonl"

SCOPE = {
    "料金プラン変更": "料金プランやオプションの変更・比較・割引の相談",
    "通信障害": "圏外、通信が遅い・つながらない（回線やエリア側の問題）",
    "請求・支払い": "請求額の確認、支払い方法、引き落とし、二重請求、滞納",
    "解約": "契約の解約、他社への乗り換え(MNP)、違約金",
    "機種変更": "新しい端末への買い替え、在庫、データ移行、下取り",
    "端末故障": "端末そのものの不具合（画面割れ、電源が入らない、充電できない等）",
    "海外ローミング": "海外での利用、渡航前の設定、海外での料金",
    "その他": "上の7つに当てはまらない用件（名義や住所の変更、ポイント、迷惑メール、店舗の営業時間、暗証番号など）",
}
STYLES = [
    "丁寧な敬語（長めで事情の説明あり）",
    "くだけた口語・タメ口",
    "怒っている・不満が強い",
    "誤字脱字や変換ミスがある",
    "とても短い（単語や一言、5〜15文字程度）",
    "長文（3〜4文、余計な前置きや別の話題も混ざる）",
    "少し曖昧で、他のカテゴリとも読めそうだが、主な用件は指定カテゴリ",
]


def build_prompt(label, styles):
    others = "、".join(l for l in LABELS if l != label)
    return (
        f"日本の携帯電話会社に届く顧客メッセージを{BATCH}件作ってください。\n"
        f"カテゴリ: {label}（{SCOPE[label]}）\n"
        f"他のカテゴリ（混同しないこと）: {others}\n"
        "文体は次を混ぜ、書き出し・状況・長さをすべて変えること:\n- " + "\n- ".join(styles) + "\n"
        "カテゴリ名をそのまま書くことは避ける。実在の会社名・個人情報は使わない。\n"
        "条件: すべて実際の顧客が窓口に送りそうな自然な日本語で、意味が通ること。"
        "どのメッセージも主な用件が指定カテゴリだと人が読んで判断できること（短い文でも用件が分かる語を含める）。\n"
        "出力は1行に1メッセージのみ。番号・記号・引用符・説明は不要。"
    )


def parse_lines(text):
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[\.\)、）．]\s*|[-*・•]\s+)", "", line).strip()
        line = line.strip('"「」').strip()
        if len(line) < 4 or line.startswith(("```", "#")) or line.endswith((":", "：")):
            continue
        if not re.search(r"[ぁ-んァ-ヶ一-龠]", line):
            continue
        out.append(line)
    return out


def norm(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text)).lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-calls", type=int, default=45)
    args = ap.parse_args()

    rows = read_jsonl(OUT)
    seen = {norm(r["text"]) for r in rows}
    rng = random.Random(42)
    models = list(GENERATORS)
    calls = 0

    for label in LABELS:
        have = sum(r["label"] == label for r in rows)
        attempts = 0
        while have < PER_LABEL and calls < args.max_calls and attempts < 6:
            attempts += 1
            styles = rng.sample(STYLES, 5)
            try:
                text, _ = chat(models[0], [{"role": "user", "content": build_prompt(label, styles)}],
                               step="generate", max_tokens=2200, temperature=0.8, retries=2)
            except LLMError as exc:
                if len(models) == 1:
                    raise SystemExit(str(exc))
                print(f"{models[0]} unavailable, switching to {models[1]}: {exc}")
                models.pop(0)
                continue
            calls += 1
            added = 0
            for line in parse_lines(text):
                if have >= PER_LABEL:
                    break
                if norm(line) in seen:
                    continue
                seen.add(norm(line))
                rows.append({"text": line, "label": label, "gen": models[0]})
                have += 1
                added += 1
            write_jsonl(OUT, rows)
            print(f"{label}: +{added} -> {have}/{PER_LABEL}", flush=True)

    print(f"total: {len(rows)} messages")
    cost_tracker.summary("generate")


if __name__ == "__main__":
    main()
