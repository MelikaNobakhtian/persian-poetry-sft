---
base_model: Qwen/Qwen3-8B
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
  - fa
datasets:
  - {HF_USER}/persian-poetry-sft
tags:
  - lora
  - poetry
  - persian
  - farsi
  - classical-poetry
  - prosody
  - aruz
---

# Qwen3-8B Persian Poetry LoRA

A LoRA adapter that teaches [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) to write
classical Persian verse (غزل، رباعی، دوبیتی، مثنوی، قطعه، قصیده، تک‌بیت) in a requested
meter (وزن عروضی), on a requested theme, from a plain-text instruction.

Base Qwen3-8B puts 14% of its hemistichs in the requested meter; with this adapter, 79–84%,
whether or not the prompt contains an example poem.

Code, data pipeline and full results: **https://github.com/MelikaNobakhtian/persian-poetry-sft**

## Versions

| revision | training | meter accuracy | stray Latin tokens* | Novelty-2 | |
|---|---|---|---|---|---|
| `main` (v1) | 2 epochs (best validation loss) | 78.7% | 13.9% of poems | 38.5 | recommended |
| `v2-6epochs` | 6 epochs | 83.7% | 28.7% of poems | 34.9 | more metrical, noisier |

\*Under the benchmark's plain sampling (temperature 1.0, no top-p). The `--persian-only`
token filter in the quick start below removes them.

## Quick start

```python
import re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, "{HF_USER}/Qwen3-8B-Persian-Poetry-LoRA").merge_and_unload()

system = "شما یک شاعر چیره‌دست فارسی هستید. بر پایهٔ قالب، موضوع و مشخصاتِ داده‌شده، شعری اصیل و تازه بسرایید."
user = """یک رباعی با مشخصات زیر بسرایید:
- موضوع: عشق و شور
- قالب: رباعی
- وزن: مفعول مفاعیل مفاعیل فعل
- تعداد ابیات: دقیقاً ۲ بیت (رباعی)

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

# block tokens that contain Latin letters (stray English/code fragments)
class PersianOnly(LogitsProcessor):
    def __init__(self, tok):
        special = set(tok.all_special_ids)
        self.ids = torch.tensor([i for i in range(tok.vocab_size)
                                 if i not in special and re.search(r"[A-Za-z]", tok.decode([i]))])
    def __call__(self, input_ids, scores):
        scores[:, self.ids.to(scores.device)] = float("-inf")
        return scores

text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=512,
                     do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                     logits_processor=[PersianOnly(tok)])
print(tok.decode(out[0], skip_special_tokens=True).split("</think>")[-1].strip())
```

Use `enable_thinking=False`: the model was trained with Qwen3's empty think block. The
GitHub repo has a CLI (`generation/generate.py`) that builds the prompt for any form,
meter and theme with the exact training templates, and an Instruction mode that adds a
long/short syllable table for the meter.

## Results

Evaluated with the prompts and metrics of the
[Beyond Meter](https://github.com/MelikaNobakhtian/persian-poetry-llm) benchmark: 128 prompts
× 5 prompting strategies, 7 classical forms + free verse, temperature 1.0. Meter accuracy is the
share of hemistichs that a ParsBERT classifier (98.7% accurate on held-out verse) assigns to the
requested meter.

| model | zero-shot | instruction | one-shot | completion | CoT | mean |
|---|---|---|---|---|---|---|
| Qwen3-8B (base) | 9.4 | 9.7 | 18.6 | 18.4 | 11.7 | 13.6 |
| **+ this adapter, v1** | **78.5** | **76.0** | **78.8** | **82.8** | **77.5** | **78.7** |
| **+ this adapter, v2** | **84.4** | **84.3** | **83.5** | **84.4** | **81.7** | **83.7** |

For reference, the benchmark paper reports 64.1% zero-shot / 95.4% one-shot for GPT-5.4 and
97.5% / 97.2% for Gemini 3.5 Flash on the same prompts.

No generated hemistich is a verbatim copy of a Ganjoor line (0 of ~9,000, both versions).

## Training

- **Data:** 49,684 prompt/poem pairs built from 72,501 Ganjoor poems in 7 forms and all
  corpus meters. Each poem is rendered through one of four benchmark prompt templates
  (zero-shot, instruction, one-shot, completion). The evaluation benchmark's exemplars and
  completion seeds are excluded from training. Dataset: [`{HF_USER}/persian-poetry-sft`](https://huggingface.co/datasets/{HF_USER}/persian-poetry-sft).
- **LoRA:** r=64, α=32, rsLoRA, dropout 0.05 (v2 continuation: 0.0), all attention and MLP
  projections; loss on the poem only.
- **Optimisation:** lr 1e-4, cosine, effective batch 64, max length 2048, fp16, one Quadro
  RTX 6000 (24 GB). v1: 1,554 steps (10% warmup), 35.6 h. v2: starts from v1's weights with a
  fresh optimizer and schedule (93 warmup steps), 3,108 more steps (4 epochs), 73.8 h.

## Limitations

- **Meaning is often loose.** Form, meter and radif are learned well; sense often is not.
  Lines can be grammatical but semantically empty, and some words are invented.
- **Higher perplexity than human verse.** Under Llama-3.1-8B, its couplets score 131–140 vs
  82 for human classical poems and 42–47 for the API models. Part of this is the invented words.
- **Learned conventions** show up out of place: a dobayti may slip into Baba Taher-style
  dialect forms, and a poem may end with a real poet's pen-name (e.g. فایز).
- **No human evaluation** of this model yet. The meter classifier only checks the 8
  benchmark meters (others count as OTHER), and does not check rhyme.

## Citation

```bibtex
@misc{nobakhtian-2026-persian-poetry-sft,
  title        = {Persian Poetry SFT: Fine-tuning Qwen3-8B to Write Classical Persian Verse in Meter},
  author       = {Nobakhtian, Melika},
  year         = {2026},
  howpublished = {\url{https://github.com/MelikaNobakhtian/persian-poetry-sft}}
}
```

For the evaluation, please also cite the benchmark:

```bibtex
@inproceedings{nobakhtian-etal-2027-beyond,
  title     = {Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic
               Quality in Persian Poetry Generation},
  author    = {Nobakhtian, Melika and Rashidi, Golboo and Ahmadi, Erfan and
               Yaghoobzadeh, Yadollah and Pilehvar, Mohammad Taher},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027},
  publisher = {Association for Computational Linguistics}
}
```
