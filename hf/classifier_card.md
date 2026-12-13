---
license: apache-2.0
language:
  - fa
base_model: HooshvareLab/bert-base-parsbert-uncased
pipeline_tag: text-classification
tags:
  - persian
  - poetry
  - prosody
  - aruz
  - meter
---

# ParsBERT Persian Meter Classifier

Classifies a Persian hemistich (مصراع) into one of the 8 most common classical meters, or
`OTHER`. This is the scorer behind the meter-accuracy numbers in
[Beyond Meter](https://github.com/MelikaNobakhtian/persian-poetry-llm) and
[persian-poetry-sft](https://github.com/MelikaNobakhtian/persian-poetry-sft).

| label | meter | name |
|---|---|---|
| 0 | فعولن فعولن فعولن فعل | متقارب مثمن محذوف (شاهنامه) |
| 1 | مفاعیلن مفاعیلن فعولن | هزج مسدس محذوف (دوبیتی) |
| 2 | مفاعلن فعلاتن مفاعلن فعلن | مجتث مثمن مخبون محذوف |
| 3 | مفعول فاعلات مفاعیل فاعلن | مضارع مثمن اخرب مکفوف محذوف |
| 4 | فاعلاتن فاعلاتن فاعلن | رمل مسدس محذوف (مثنوی) |
| 5 | فعلاتن مفاعلن فعلن | خفیف مسدس مخبون |
| 6 | فعلاتن فعلاتن فعلاتن فعلن | رمل مثمن مخبون محذوف |
| 7 | مفعول مفاعیل مفاعیل فعل | وزن رباعی |
| 8 | OTHER | any other meter |

**Held-out test set** (Ganjoor hemistichs not seen in training): accuracy 98.65%, macro-F1 98.51.
1.2% of OTHER hemistichs are assigned to a target meter; 0.2% of target-meter hemistichs are
called OTHER.

## Use

```python
# pip install torch transformers; get parsbert_meter.py from either GitHub repo above
from huggingface_hub import snapshot_download
from parsbert_meter import MeterChecker

path = snapshot_download("{HF_USER}/parsbert-persian-meter")
checker = MeterChecker(path)
```

See `evaluation/parsbert_meter.py` for the `MeterChecker` API, which scores single hemistichs
or whole poems against an intended meter.

## Limits

Input is the written text without diacritics, so the model learns meter from spelling and
word patterns, not from scansion. It can be fooled by text in the right rhythm that is
not verse, and it has not been tested on modern or non-Ganjoor poetry.
