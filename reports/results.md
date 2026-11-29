# Results

## Held-out synthetic test set (`test`)

n = 100 messages

| Approach | Accuracy | Macro F1 | Cost / 1,000 msgs (JPY) | p50 | p95 |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 94.0% | 0.938 | 0.00 | 1 ms | 1 ms |
| BERT fine-tuned | 96.0% | 0.960 | 0.00 | 14 ms | 21 ms |
| Qwen3.7 Flash (few-shot) | 97.0% | 0.971 | 0.93 | 1550 ms | 1958 ms |
| DeepSeek V4 Flash (few-shot) | 91.0% | 0.910 | 2.72 | 1908 ms | 5117 ms |
| GPT-6 Luna (few-shot) | 98.0% | 0.980 | 4.28 | 1554 ms | 1802 ms |

### F1 per category

| Category | TF-IDF + LogReg | BERT fine-tuned | Qwen3.7 Flash (few-shot) | DeepSeek V4 Flash (few-shot) | GPT-6 Luna (few-shot) |
|---|---|---|---|---|---|
| 料金プラン変更 | 0.82 | 0.91 | 1.00 | 0.86 | 1.00 |
| 通信障害 | 1.00 | 0.96 | 1.00 | 1.00 | 1.00 |
| 請求・支払い | 0.89 | 0.96 | 0.96 | 0.89 | 0.96 |
| 解約 | 0.92 | 0.96 | 1.00 | 0.91 | 1.00 |
| 機種変更 | 0.96 | 0.93 | 0.92 | 0.81 | 0.96 |
| 端末故障 | 1.00 | 0.96 | 1.00 | 0.93 | 1.00 |
| 海外ローミング | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| その他 | 0.96 | 1.00 | 0.89 | 0.88 | 0.92 |

### Confusion matrices

![TF-IDF + LogReg](confusion_baseline.png)
![BERT fine-tuned](confusion_bert.png)
![Qwen3.7 Flash (few-shot)](confusion_qwen.png)
![DeepSeek V4 Flash (few-shot)](confusion_deepseek.png)
![GPT-6 Luna (few-shot)](confusion_gpt.png)

## Hand-written test set (`test_manual`)

_Not evaluated yet: `data/test_manual.jsonl` is empty._

## How to read cost and latency

- LLM cost is the amount billed by OpenRouter, converted at 150 JPY/USD.
- Local models have no per-call fee; hardware and electricity are not included.
- LLM latency was measured sequentially (one request after another), end to end through the OpenRouter API, from Japan, network included.
- Local latency is one message at a time (BERT on a GTX 1650 with weights saved in fp16 and run in fp32, baseline on CPU).

## Five errors, commented

The most frequent confusions (all approaches together) are 料金プラン変更 → 請求・支払い (4),
then, with 3 each, 料金プラン変更 → 機種変更, 解約 → 機種変更, 請求・支払い → その他 and 機種変更 → その他.

| Message | True | Predicted | Likely reason |
|---|---|---|---|
| 月々の支払いを抑えたいです。 | 料金プラン変更 | 請求・支払い (baseline, BERT) | 支払い is a billing word; the intent (pay less) is in 抑えたい, which means changing plan. |
| データ容量増やすの、いくら？ | 料金プラン変更 | 機種変更 (baseline, BERT) | データ often appears in handset-change messages (データ移行). With 500 examples the surface word wins over the meaning of 容量を増やす. |
| MNPしたいんだけど、どうすればいい？ | 解約 | 機種変更 (BERT, DeepSeek) | MNP (number portability) means leaving for another carrier. Without that domain knowledge it reads as a generic procedure about switching. |
| 在庫が全然ないってどういうこと？予約したのに全然入荷しないんだけど、いつになったら買えるの？ | 機種変更 | その他 (Qwen), 端末故障 (DeepSeek) | The word for a handset never appears: stock and pre-order imply it. The angry tone adds no category signal. |
| 納得いかない。 | 請求・支払い | 解約 (baseline), その他 (Qwen, DeepSeek, GPT) | No intent in the text. This is a data problem, not a model problem: a real system should ask a follow-up question. |

**Statistical caution:** with 100 test messages, one message is one point of accuracy. The gaps
between GPT (98), Qwen (97), BERT (96) and the baseline (94) are too small to rank them.
