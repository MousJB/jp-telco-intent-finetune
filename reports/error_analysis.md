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
