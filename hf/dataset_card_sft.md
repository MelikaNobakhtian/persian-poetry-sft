---
license: cc-by-4.0
language:
  - fa
task_categories:
  - text-generation
tags:
  - poetry
  - persian
  - farsi
  - instruction-tuning
  - sft
pretty_name: Persian Poetry SFT
size_categories:
  - 10K<n<100K
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.parquet
      - split: validation
        path: data/validation.parquet
---

# Persian Poetry SFT

Chat-format instruction data for writing classical Persian poetry: 49,439 training and
13,246 validation samples. Each sample asks for a poem of a given form, meter, theme and
length, and the answer is a real poem from [Ganjoor](https://ganjoor.net) that meets that
request. Used to train [`{HF_USER}/Qwen3-8B-Persian-Poetry-LoRA`](https://huggingface.co/{HF_USER}/Qwen3-8B-Persian-Poetry-LoRA).

The prompts come in four formats, the generation strategies of the
[Beyond Meter](https://github.com/MelikaNobakhtian/persian-poetry-llm) evaluation benchmark:

| strategy | the prompt gives | samples (train) |
|---|---|---|
| `zero_shot` | form, meter, theme, length | 12,364 |
| `instruction` | the same plus the form's structure and a long/short syllable table for the meter | 12,378 |
| `one_shot` | the same as zero-shot plus one example poem of the same form and meter (not the target) | 12,325 |
| `completion` | the first couplet; the answer continues the poem | 12,372 |

```python
from datasets import load_dataset
ds = load_dataset("{HF_USER}/persian-poetry-sft")
print(ds["train"][0]["messages"])   # [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]
```

## How it was built

From the [Ganjoor Enriched](https://huggingface.co/datasets/{HF_USER}/ganjoor-enriched) corpus
(themes come from its LLM annotations):

1. Keep verse poems with 1–30 couplets in the 7 forms the benchmark covers (غزل، رباعی، مثنوی،
   قطعه، قصیده، تک‌بیت، دوبیتی), using Ganjoor's own form and meter labels.
2. Drop poems whose length contradicts their form (e.g. a 3-couplet rubai) and the source
   poems of the benchmark's 60 completion seeds, so the benchmark stays unseen.
3. Hold out a validation set stratified by form (3,375 poems).
4. Render each poem through up to 4 strategies, capping each form's sample count and each
   meter at 30% of a form's samples.

All corpus meters are kept, not only the benchmark's 8. Code:
[persian-poetry-sft/sft_data](https://github.com/MelikaNobakhtian/persian-poetry-sft/tree/main/sft_data).

## Fields

`sample_id`, `poem_id` (Ganjoor id), `poet_slug`, `strategy`, `form_key`, `meter`, `theme`,
`length_low`, `length_high`, `couplets`, `exemplar_id` (one-shot only), `messages`.

## Notes

- Samples whose poem, or whose one-shot example, is by a poet who died in 1375 AH (~1955 CE) or
  later are left out because of copyright (245 train, 47 validation). The released model was
  trained on the full 49,684 / 13,293 samples.
- For two meters (رباعی and متقارب), the Instruction prompt marks the final foot فعل as `— —`;
  the correct scansion there is `U —` (فَعَل). This matches what the model was trained on.

## License

Formatting and prompts: CC BY 4.0. Poem texts: from Ganjoor, public domain.
