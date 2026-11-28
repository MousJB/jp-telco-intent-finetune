---
language: ja
license: apache-2.0
base_model: tohoku-nlp/bert-base-japanese-v3
pipeline_tag: text-classification
---

# jp-telco-intent-bert

Japanese BERT fine-tuned to route mobile-carrier support messages into 8 categories:
料金プラン変更, 通信障害, 請求・支払い, 解約, 機種変更, 端末故障, 海外ローミング, その他.

Trained on 500 **synthetic** messages whose labels have not been human-verified. It is a
portfolio demonstration, not a production model. Code, data and results:
https://github.com/MousJB/jp-telco-intent-finetune
