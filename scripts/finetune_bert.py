"""Step 4: fine-tune a Japanese BERT on the local GPU (run with .venv-train).

  python scripts/finetune_bert.py                 train, predict, push if HF_TOKEN
  python scripts/finetune_bert.py --predict-only  re-predict (e.g. after filling test_manual)
  python scripts/finetune_bert.py --push-only     upload models/bert-final
  python scripts/finetune_bert.py --low-disk      base weights stay in RAM, final model saved in fp16

Model: tohoku-nlp/bert-base-japanese-v3 -- the reference Japanese BERT (Apache-2.0),
MeCab(unidic-lite)+WordPiece tokenizer, ~110M parameters, fits in 4 GB of VRAM with fp16.
"""
import argparse
import gc
import io
import os
import shutil
import time
import urllib.request

from common import DATA, LABELS, MODELS, REPORTS, ROOT, read_jsonl, write_jsonl

os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from transformers import (AutoConfig, AutoModelForSequenceClassification,  # noqa: E402
                          AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments, set_seed)

BASE = "tohoku-nlp/bert-base-japanese-v3"
HUB_ID = "MousJB/jp-telco-intent-bert"
FINAL = MODELS / "bert-final"
MAX_LEN = 128


def load_base(low_disk):
    labels = dict(id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    if not low_disk:
        return AutoModelForSequenceClassification.from_pretrained(BASE, **labels)
    with urllib.request.urlopen(f"https://huggingface.co/{BASE}/resolve/main/pytorch_model.bin", timeout=600) as resp:
        weights = io.BytesIO(resp.read())
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = AutoModelForSequenceClassification.from_config(
        AutoConfig.from_pretrained(BASE, **labels))
    missing, _ = model.load_state_dict(state, strict=False)
    del state, weights
    # Only the new classification head may be absent from the checkpoint.
    if set(missing) - {"classifier.weight", "classifier.bias"}:
        raise RuntimeError(f"base weights not loaded: {sorted(missing)[:5]}")
    return model.float()


def train(device, low_disk=False):
    set_seed(42)
    vram_mb = torch.cuda.get_device_properties(0).total_memory / 2**20 if device == "cuda" else 0
    batch = 16 if device != "cuda" or vram_mb >= 4000 else 8
    print(f"device={device} vram={vram_mb:.0f}MB batch={batch}")

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    if device == "cuda":
        torch.zeros(1, device=device)  # reserve the CUDA context before loading weights
    model = load_base(low_disk)
    gc.collect()
    rows = read_jsonl(DATA / "train.jsonl")
    ds = Dataset.from_dict({
        "text": [r["text"] for r in rows],
        "labels": [LABELS.index(r["label"]) for r in rows],
    }).map(lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN),
           batched=True, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=str(MODELS / "tmp"),
        per_device_train_batch_size=batch,
        num_train_epochs=3,
        learning_rate=3e-5,
        weight_decay=0.01,
        fp16=device == "cuda",
        save_strategy="no",
        logging_steps=8,
        report_to=[],
        seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=DataCollatorWithPadding(tokenizer))
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
    print(f"training took {seconds:.0f}s, peak VRAM {peak:.0f}MB")
    # Small disk: drop the downloaded base checkpoint before writing the final one.
    gc.collect()
    shutil.rmtree(ROOT / ".hf-cache" / "hub", ignore_errors=True)
    print(f"free disk before saving: {shutil.disk_usage(ROOT).free / 2**30:.2f} GiB")
    FINAL.mkdir(parents=True, exist_ok=True)
    (trainer.model.half() if low_disk else trainer.model).save_pretrained(FINAL)
    tokenizer.save_pretrained(FINAL)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "train_info.txt").write_text(
        f"base={BASE}\ndevice={torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}\n"
        f"examples={len(rows)}\nbatch={batch}\nepochs=3\nfp16={device == 'cuda'}\n"
        f"train_seconds={seconds:.0f}\npeak_vram_mb={peak:.0f}\n", encoding="utf-8")


def predict(device):
    tokenizer = AutoTokenizer.from_pretrained(FINAL if FINAL.exists() else HUB_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        FINAL if FINAL.exists() else HUB_ID, dtype=torch.float32).to(device).eval()

    def one(text):
        start = time.perf_counter()
        enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.no_grad():
            idx = model(**enc).logits.argmax(-1).item()  # .item() syncs the GPU
        return model.config.id2label[idx], time.perf_counter() - start

    for _ in range(5):  # warm-up, not timed
        one("ウォームアップです")
    out = []
    for split in ("test", "test_manual"):
        rows = read_jsonl(DATA / f"{split}.jsonl")
        correct = 0
        for r in rows:
            pred, latency = one(r["text"])
            correct += pred == r["label"]
            out.append({"split": split, "text": r["text"], "label": r["label"],
                        "pred": pred, "latency_s": round(latency, 5)})
        if rows:
            print(f"{split}: accuracy {correct / len(rows):.3f} ({len(rows)} messages)")
    write_jsonl(REPORTS / "preds_bert.jsonl", out)


def push():
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN not set: model NOT pushed. Add it to .env then run --push-only.")
        return
    from huggingface_hub import HfApi
    card = ROOT / "MODEL_CARD.md"
    api = HfApi(token=token)
    api.create_repo(HUB_ID, exist_ok=True)
    api.upload_folder(repo_id=HUB_ID, folder_path=str(FINAL))
    if card.exists():
        api.upload_file(repo_id=HUB_ID, path_or_fileobj=str(card), path_in_repo="README.md")
    print(f"pushed to https://huggingface.co/{HUB_ID}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--push-only", action="store_true")
    ap.add_argument("--low-disk", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / ".env")
    if args.push_only:
        return push()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.predict_only:
        train(device, args.low_disk)
    predict(device)
    if not args.predict_only:
        push()


if __name__ == "__main__":
    main()
