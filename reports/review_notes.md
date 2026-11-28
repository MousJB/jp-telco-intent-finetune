# Label review status

**No human has checked the labels yet.** The project owner asked for the pipeline to run
unattended, so `data/review.csv` was produced but its `ok` column is empty.

An AI assistant read the 100 sampled rows (this is not a substitute for human review):

- Most messages are coherent and match their category.
- A few carry no intent at all and cannot be classified from the text alone
  (e.g. rows `確認します。` and `お願いします。`, labelled 請求・支払い).
- Many messages are short and keyword-heavy, which makes this dataset easier than real
  support traffic.

A first generator (`z-ai/glm-4.7-flash`) was discarded: too many wrong labels and
meaningless lines. The dataset in the repository comes from `google/gemma-4-26b-a4b-it`.

## Applying a review later

Fill the `ok` column (see `scripts/make_review.py`), then:

```
python scripts/split_data.py
.venv-train python scripts/finetune_bert.py      # retrain
python scripts/evaluate.py
```

If test messages change, delete `reports/preds_qwen.jsonl` / `preds_deepseek.jsonl` only if you
also changed the few-shot examples; labels are re-read from the data files.
