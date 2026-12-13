# Persian Poetry SFT

**Teaching an 8B open model to write classical Persian verse in the requested meter.**

[![Model](https://img.shields.io/badge/🤗%20model-Qwen3--8B--Persian--Poetry--LoRA-yellow)](https://huggingface.co/melino2000/Qwen3-8B-Persian-Poetry-LoRA)
[![Dataset](https://img.shields.io/badge/🤗%20data-ganjoor--enriched-blue)](https://huggingface.co/datasets/melino2000/ganjoor-enriched)
[![Dataset](https://img.shields.io/badge/🤗%20data-persian--poetry--sft-blue)](https://huggingface.co/datasets/melino2000/persian-poetry-sft)
[![License](https://img.shields.io/badge/code-MIT-lightgrey)](LICENSE)

Classical Persian poetry is written in *aruz* (عروض), a quantitative meter that fixes the
pattern of long and short syllables in every hemistich. Open models of this size rarely
manage it: asked for a ghazal or a rubai in a given meter, Qwen3-8B puts 14% of its
hemistichs in that meter.

This project builds an instruction dataset from the [Ganjoor](https://ganjoor.net) corpus,
fine-tunes Qwen3-8B on it with LoRA, and releases the model, the data and the full pipeline.
The adapter takes meter accuracy from **14% to 79–84%**, under every prompting strategy tested,
and the model no longer needs an example poem in the prompt.

![Meter accuracy of the base and fine-tuned model under five prompting strategies](figures/meter_by_strategy.png)

| | |
|---|---|
| 🤗 **Model** | [`Qwen3-8B-Persian-Poetry-LoRA`](https://huggingface.co/melino2000/Qwen3-8B-Persian-Poetry-LoRA): LoRA adapter, two versions (v1 on `main`, v2 on `v2-6epochs`) |
| 🤗 **Ganjoor Enriched** | [131,497 Ganjoor texts](https://huggingface.co/datasets/melino2000/ganjoor-enriched) with verse/prose labels, corrected forms, and LLM-extracted theme, keywords and key phrases |
| 🤗 **Persian Poetry SFT** | [62,685 chat-format samples](https://huggingface.co/datasets/melino2000/persian-poetry-sft): form, meter, theme and length in, a real poem out |
| 📂 **This repo** | the full pipeline: corpus correction, enrichment, dataset building, training, generation, evaluation, and every result behind the numbers below |

For evaluation it uses the prompts and metrics of the
[Beyond Meter](https://github.com/MelikaNobakhtian/persian-poetry-llm) benchmark (Findings of
EACL 2027), a separate project; see [Evaluation setup](#evaluation-setup).

<p dir="rtl">این مخزن یک مدل زبانی بازِ ۸ میلیارد پارامتری (Qwen3-8B) را با داده‌های گنجور برای سرودن شعر کلاسیک فارسی در وزن و قالبِ خواسته‌شده تنظیم می‌کند. دقت وزنِ مدل از ۱۴٪ به ۷۹ تا ۸۴٪ می‌رسد، بی‌آنکه نیازی به شعرِ نمونه در پرامپت باشد. مدل، داده‌ها، کد و همهٔ نتایج در دسترس است.</p>

## Samples

Each block is one prompt from the benchmark grid, zero-shot (no example poem in the prompt).
On the right is v1's poem, **picked** from poems the classifier scores 100% in meter that
contain no Latin tokens. On the left is the base model's poem for the same prompt, not picked.
Form, meter and *radif* come out right after fine-tuning; the meaning is often loose. All 640
poems per model are in [`results/generated/`](results/generated/).

<table dir="rtl">
<tr><td colspan="2" align="center"><b>رباعی</b> · مسائل عرفانی · <code>مفعول مفاعیل مفاعیل فعل</code></td></tr>
<tr><th>✅ <span dir="ltr">+ LoRA v1 · 100% in meter</span></th><th>❌ <span dir="ltr">Qwen3-8B base · 0% in meter</span></th></tr>
<tr><td>
بی معرفتی خویش هر دم پرسیدن &emsp;✦&emsp; بیسر و بنی نام و هنر پرسیدن<br>
چون گرد درت گشتم آهنگ خداست &emsp;✦&emsp; در وادی تو از چه گذر پرسیدن
</td><td>
در لحظه ملاقات می‌بینم محبّت &emsp;✦&emsp; خود نیز نیست و محبّت نیست این خود
</td></tr>
<tr><td colspan="2" align="center"><b>غزل</b> (سه بیتِ نخست) · عشق و دلتنگی · <code>فعلاتن فعلاتن فعلاتن فعلن</code></td></tr>
<tr><th>✅ <span dir="ltr">+ LoRA v1 · 100% in meter</span></th><th>❌ <span dir="ltr">Qwen3-8B base · 0% in meter</span></th></tr>
<tr><td>
چون صبا بر هوئی از سر زلفت بگذشت؟ &emsp;✦&emsp; کجروی چون شب و شامت سر زلفت بگذشت؟<br>
بو که میگرید مغزم به وداع زمانه &emsp;✦&emsp; کاش بیرون ز جهانت سر زلفت بگذشت<br>
دی دل ژرف عجائی عشق دانی، ور نی &emsp;✦&emsp; پر سکندر، از زنگی بسر زلفت بگذشت
</td><td>
دلتنگی شد که نه چشمه چشمه &emsp;✦&emsp; به سوی چشمه چشمه گر گر گر<br>
صبح که خیابان را دل به دل چرخاند &emsp;✦&emsp; جست و جو کرد چشمه چشمه گر گر<br>
نگاهت که به زخمی سر می کشید &emsp;✦&emsp; در خانهٔ خود را به دل چشمه چشمه گر گر
</td></tr>
<tr><td colspan="2" align="center"><b>دوبیتی</b> · سرور و شادی · <code>مفاعیلن مفاعیلن فعولن</code></td></tr>
<tr><th>✅ <span dir="ltr">+ LoRA v1 · 100% in meter</span></th><th>❌ <span dir="ltr">Qwen3-8B base · 0% in meter</span></th></tr>
<tr><td>
یکی را طالع فرخنده جویند &emsp;✦&emsp; سر او طوق مروارید مویند<br>
هنوز اندر خور باده نبوده &emsp;✦&emsp; چو پیمانه به کف با دست بینند
</td><td>
در سروری شادی می‌سوزم با فریاد &emsp;✦&emsp; سالکان را به شیطنت افتاده کردند واداد
</td></tr>
<tr><td colspan="2" align="center"><b>تک‌بیت</b> · عشق و دلتنگی · <code>فعلاتن مفاعلن فعلن</code></td></tr>
<tr><th>✅ <span dir="ltr">+ LoRA v1 · 100% in meter</span></th><th>❌ <span dir="ltr">Qwen3-8B base · 0% in meter</span></th></tr>
<tr><td>
خون من گشت دل ز فرسودن &emsp;✦&emsp; آن نکویی که از برای تو بود
</td><td>
در دل چاهی که چشمان شوم گم شده &emsp;✦&emsp; به جای نجات، اثربخشی را از دست داده
</td></tr>
</table>

## Quick start

```bash
pip install -r requirements.txt
python generation/generate.py --form rubai --meter "مفعول مفاعیل مفاعیل فعل" --theme "عشق و شور"
python generation/generate.py --form ghazal --meter "مفاعلن فعلاتن مفاعلن فعلن" \
    --theme "وصف طبیعت و فصل‌ها" --beyts 5-7 --strategy instruction
```

`generate.py` builds the prompt with the exact templates the model was trained on. It accepts
any of the 7 forms and any meter written as feet, and downloads Qwen3-8B plus the adapter
(about 16 GB in bf16; a 24 GB GPU is enough). Add `--revision v2-6epochs` for v2. Plain Python
usage is on the [model card](https://huggingface.co/melino2000/Qwen3-8B-Persian-Poetry-LoRA).

By default it blocks tokens that contain Latin letters, because under plain sampling the
fine-tuned model sometimes drifts into English or code fragments (see [Limitations](#limitations)).
`--paper-sampling` turns that off and uses the benchmark's protocol (temperature 1.0, no top-p).

## Results

### Evaluation setup

The model is evaluated with the prompts and metrics of the
[Beyond Meter](https://github.com/MelikaNobakhtian/persian-poetry-llm) benchmark: 128 specs (7
classical forms + free verse, 1–4 meters and 4 themes per form) × 5 prompting strategies, at
temperature 1.0. Meter accuracy is the share of hemistichs that a ParsBERT classifier (98.7% accurate
on held-out verse) assigns to the requested meter. The benchmark's prompt exemplars, completion
seeds and scorers are used unchanged from its repository (`tools/get_benchmark.sh`); its
completion seeds and their source poems were kept out of training.

**Meter accuracy (%) by prompting strategy**

| model | zero-shot | instruction | one-shot | completion | CoT | mean | exemplar gap* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B (base) | 9.4 | 9.7 | 18.6 | 18.4 | 11.7 | 13.6 | 8.9 |
| **+ LoRA v1** (2 epochs) | **78.5** | **76.0** | **78.8** | **82.8** | **77.5** | **78.7** | **3.6** |
| **+ LoRA v2** (6 epochs) | **84.4** | **84.3** | **83.5** | **84.4** | **81.7** | **83.7** | **−0.4** |

\*mean of one-shot and completion (prompts that contain human verse) minus mean of zero-shot and
instruction (prompts that only describe the meter). CoT was not among the training formats.

**Other measures** (mean over the 40 strategy × form groups)

| model | meter | Distinct-2 ↑ | Novelty-2 ↑ | Self-BLEU ↓ | PPL (Llama-3.1-8B, per couplet) | verbatim Ganjoor lines | poems with Latin tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B (base) | 13.6 | 82.9 | 31.9 | 5.9 | 67.5 | 12 | 3.8% |
| **+ LoRA v1** | 78.7 | **95.5** | **38.5** | **3.7** | 139.6 | **0** | **13.9%** |
| **+ LoRA v2** | **83.7** | 95.2 | 34.9 | 3.9 | 131.3 | **0** | 28.7% |

### What the numbers say

1. **The model no longer needs an example.** The base model does twice as well when the prompt
   contains a human poem (18–19% vs 9–10%). After fine-tuning that gap is gone: the model writes
   in the requested meter from a plain description about as well as from an example.
2. **Meter kept improving after validation loss stopped improving.** Validation loss bottoms out
   at epoch 2 (v1) and rises through epoch 6. Over the same epochs meter accuracy on a fixed
   probe set climbs from 71% to 84%, ending at 82%. Loss on held-out poems is a poor guide to
   formal skill. The extra training cost lexical novelty (38.5 → 34.9) and doubled the stray
   Latin tokens, which is why v1 is the default.

   ![Training trajectory](figures/training_trajectory.png)

3. **No memorisation detected.** Not one of the ~9,000 hemistichs from either version matches a
   Ganjoor line word for word, while the base model reproduces 12 famous lines. Distinct-2 and
   Novelty-2 both rise.
4. **Higher perplexity than human verse.** Fine-tuned poems are less predictable (131–140) than the
   base model's (67.5) and than human classical poems, which score 82.3 under the same scorer in
   the benchmark paper. Part of that is novel word combinations and part is invented words; the
   samples above show both.

### For reference: models evaluated in the benchmark paper

The Beyond Meter paper scored four API models on the same grid with the same scorers. Their
numbers below are taken from that paper's repository (not stored here; print them with
`python tools/build_tables.py --with-benchmark`).

| model | zero-shot | instruction | one-shot | completion | CoT | mean |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 3.5 Flash | 97.5 | 97.9 | 97.2 | 95.8 | 96.5 | 97.0 |
| GPT-5.4 | 64.1 | 62.3 | 95.4 | 97.3 | 48.6 | 73.5 |
| DeepSeek-V4-Flash | 61.8 | 62.4 | 81.7 | 92.5 | 49.5 | 69.6 |
| Gemma 4 26B-A4B | 20.7 | 25.0 | 57.2 | 48.9 | 21.3 | 34.6 |

Without an example in the prompt, the fine-tuned 8B model is ahead of GPT-5.4 and
DeepSeek-V4-Flash; with one, they are ahead, and Gemini 3.5 Flash leads everywhere. Zero-shot,
one-shot and completion prompts are byte-identical to those the API models received. The
Instruction and CoT columns are not like-for-like: this project's Instruction prompts mark the
final foot فعل of two meters as `— —` in 24 of 128 specs (the API models saw `U —`), and its CoT
prompt asks for JSON output rather than a `<thinking>` block.

## Limitations

- **Meaning.** The model learned form much better than sense: lines are often grammatical but
  vague, and some words are invented. There is no human evaluation of these outputs yet.
- **Stray Latin tokens.** Under plain temperature-1.0 sampling, 13.9% (v1) / 28.7% (v2) of poems
  contain English or code fragments (`Bind`, `string`, ...), and one v1 poem degenerated into a
  repeated token. `generate.py` blocks these tokens by default. Whether more conservative
  sampling alone also fixes it has not been measured.
- **Learned conventions out of place.** A dobayti may slip into Baba Taher-style dialect
  forms, and a poem may end with a real poet's pen-name (e.g. فایز, Fayez Dashti).
- **What the classifier checks.** It recognises 8 meters (everything else is `OTHER`), reads
  text without diacritics, and does not check rhyme.
- **Syllable table.** In the Instruction template, the final foot فعل of the rubai and
  motaqareb meters is marked `— —`; the correct scansion there is `U —` (فَعَل). The model was
  trained and evaluated with this table as is.

## How it was built

```
ganjoor-data (239 poets, 133,084 texts)
  │  ganjoor/04_apply_corrections.py   + ContentType (Verse/Prose), Generic→Takbeyt for 1-couplet poems
  │  ganjoor/05_enrich.py              + theme / keywords / key phrases (DeepSeek-V4-Flash), 117,453 poems
  ▼
sft_data/stage1_join.py      verse poems with 1–30 couplets, joined with their annotations   117,381
sft_data/stage2_form_meter.py   form from Ganjoor's PoemFormat, meter normalised to feet     77,169 usable
sft_data/stage3_split.py     structural filter, benchmark-seed exclusion, stratified val    72,501 / 3,375
sft_data/stage4_render.py    render through 4 benchmark prompt templates                    49,684 / 13,293
  ▼
training/train_sft.py        LoRA r=64 α=32 rsLoRA, lr 1e-4 cosine, batch 64, 2 epochs  →  v1
training/train_continue.py   4 more epochs from v1, probe generations at every checkpoint →  v2
  ▼
generation/run_generate.py   the 128 × 5 benchmark grid      evaluation/run_eval.sh   all metrics
```

**Ganjoor corrections.** Ganjoor mixes prose works with poetry and has no field that says which
is which. A text whose lines are mostly prose paragraphs is labelled `Prose` (5,349 texts). Separately,
4,711 single couplets were filed as `Generic`; they are tak-beyts by definition and are relabelled.
Exploratory statistics are in [`ganjoor/stats/`](ganjoor/stats/).

**Training data.** Each poem's own form, meter, theme and length fill a benchmark prompt. The
answer is the poem itself, and loss is computed on the poem only. All corpus meters are used,
not just the benchmark's 8: the Instruction template's syllable table was extended to every meter
whose feet it knows. One-shot exemplars are other poems of the same form and meter. The
benchmark's own exemplars and completion seeds never appear as training targets. No meter may
exceed 30% of a form's samples.

**Hardware.** One Quadro RTX 6000 (24 GB, Turing): fp16 rather than bf16, SDPA attention
rather than FlashAttention-2, batch 1 × 64 gradient accumulation. v1 took 35.6 h and v2 a further 73.8 h.

## Reproducing

```bash
# 0. inputs: the evaluation benchmark (exemplars, seeds, scorers) and ganjoor-data
bash tools/get_benchmark.sh                                # -> external/persian-poetry-llm
git clone https://github.com/ganjoor/ganjoor-data external/ganjoor-data
git -C external/ganjoor-data checkout e55b94fea          # 2026-08-29 export
python ganjoor/04_apply_corrections.py --apply

# 1. annotations: either download them (ganjoor-enriched on the Hub) or re-run the LLM
cp ganjoor/providers.example.json ganjoor/providers.json   # any OpenAI-compatible endpoint
DEEPSEEK_API_KEY=... python ganjoor/05_enrich.py            # writes work/enrichment_output.jsonl

# 2. training data (CPU, ~10 min)
python sft_data/stage1_join.py && python sft_data/stage2_form_meter.py && python sft_data/stage3_split.py
python sft_data/stage4_render.py --split train && python sft_data/stage4_render.py --split val

# 3. training (one 24 GB GPU)
python training/train_sft.py                               # v1
python training/train_continue.py --init-adapter work/qwen3-8b-poetry-lora --epochs 4   # v2

# 4. benchmark generations and scores (needs the meter classifier in models/)
python generation/run_generate.py --adapter work/qwen3-8b-poetry-lora --tag sft --out-dir work/gen
python generation/to_paper_csv.py --in-dir work/gen --tag sft --model qwen3-8b-sft-v1 --out work/sft.csv
bash evaluation/run_eval.sh work/sft.csv work/eval/v1

# 5. tables and figures from results/ (CPU, seconds)
python tools/build_tables.py && python tools/make_figures.py
```

Run from these files, stages 1–4 of step 2 reproduce the released training set **byte for byte**
(all seven intermediate files were checked against the originals). Paths are set in
[`config.py`](config.py) and can be overridden with `GANJOOR_DIR`, `BENCHMARK_DIR` and `WORK_DIR`.

## Repository layout

```
config.py                 paths (GANJOOR_DIR, BENCHMARK_DIR, WORK_DIR), copyright cutoff for recent poets
ganjoor/                  corpus EDA, the two corrections, LLM enrichment, dataset export, stats/
sft_data/                 prompts.py + benchmark_cells.py (the prompt templates used for training and
                          evaluation), stages 1–4, Hub export
training/                 train_sft.py (v1), train_continue.py (v2, with per-checkpoint probes)
generation/               generate.py (write a poem), run_generate.py (benchmark grid), to_paper_csv.py
evaluation/               run_eval.sh (calls the benchmark's scorers), memorization_check.py,
                          compute_semantic_similarity.py
results/                  every generated poem, poem- and group-level scores, training trajectory,
                          summary tables
tools/                    get_benchmark.sh, build_tables.py, make_figures.py
hf/                       model and dataset cards, upload.py
```

## Licence

Code: MIT. Results and annotations: CC BY 4.0. Poem texts come from [Ganjoor](https://ganjoor.net);
poets who died in 1955 or later are left out of the published data. Details in
[`DATA_LICENSE.md`](DATA_LICENSE.md). The adapter follows Qwen3's Apache-2.0 licence.

## Citation

```bibtex
@misc{nobakhtian-2026-persian-poetry-sft,
  title        = {Persian Poetry SFT: Fine-tuning Qwen3-8B to Write Classical Persian Verse in Meter},
  author       = {Nobakhtian, Melika},
  year         = {2026},
  howpublished = {\url{https://github.com/MelikaNobakhtian/persian-poetry-sft}}
}
```

If you use the evaluation numbers, please also cite the benchmark they come from:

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

## Acknowledgements

[Ganjoor](https://ganjoor.net) and its volunteers for the corpus,
[Qwen](https://huggingface.co/Qwen/Qwen3-8B) for the base model, and
[HooshvareLab](https://huggingface.co/HooshvareLab/bert-base-parsbert-uncased) for ParsBERT.
The training recipe follows InstructPoet-AR (Findings of ACL 2026).
