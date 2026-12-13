---
license: cc-by-4.0
language:
  - fa
task_categories:
  - text-generation
  - text-classification
tags:
  - poetry
  - persian
  - farsi
  - classical-poetry
  - ganjoor
pretty_name: Ganjoor Enriched
size_categories:
  - 100K<n<1M
configs:
  - config_name: default
    data_files: data/poems.parquet
---

# Ganjoor Enriched

131,497 classical Persian poems and prose texts from [Ganjoor](https://ganjoor.net), with:

- **`content_type`**: `Verse` / `Prose` / `Unknown`. Ganjoor mixes prose works (e.g.
  Kimiya-ye Sa'adat, Asrar al-Towhid, Kashf al-Asrar) with poetry and has no field saying which
  is which. A text is `Prose` when more than half of its lines are prose paragraphs.
  Result: 126,145 Verse, 5,348 Prose, 4 Unknown.
- **corrected `poem_format`**: 4,711 one-couplet poems that Ganjoor files as `Generic` are
  relabelled `Takbeyt` (a one-couplet poem is a tak-beyt by definition).
- **`theme`, `keywords`, `key_phrases`** (Persian) for 115,872 verse poems of 1–30 couplets,
  extracted with DeepSeek-V4-Flash. These annotations are model output and were not checked by hand.

Built from [ganjoor/ganjoor-data](https://github.com/ganjoor/ganjoor-data) (export of
2026-08-29, 239 poets). Code: [persian-poetry-sft/ganjoor](https://github.com/MelikaNobakhtian/persian-poetry-sft/tree/main/ganjoor).

```python
from datasets import load_dataset
ds = load_dataset("{HF_USER}/ganjoor-enriched", split="train")
hafez = ds.filter(lambda r: r["poet_slug"] == "hafez" and r["poem_format"] == "Ghazal")
print(hafez[0]["theme"], hafez[0]["keywords"])
```

## Fields

| field | |
|---|---|
| `poem_id`, `url` | Ganjoor id and page |
| `poet_slug`, `poet`, `title`, `full_title` | |
| `content_type` | `Verse` / `Prose` / `Unknown` (added) |
| `poem_format` | form of the first section: `Ghazal`, `Robaee`, `Masnavi`, `Ghete`, `Ghaside`, `Takbeyt`, `Dobeyti`, `Generic`, ... (corrected) |
| `section_formats` | form of every section |
| `meter` | Ganjoor's meter label, e.g. `مفاعیلن مفاعیلن مفاعیلن مفاعیلن (هزج مثمن سالم)`; see [Missing values](#missing-values) |
| `rhyme_letters` | rhyme letters (قافیه); see [Missing values](#missing-values) |
| `n_couplets` | |
| `text` | one line per hemistich (verse) or paragraph (prose), with Ganjoor's diacritics |
| `verse_positions` | per line: `Right` / `Left` (first / second hemistich), `Paragraph`, ... |
| `theme`, `keywords`, `key_phrases` | LLM annotations (null if not annotated) |

**Annotation prompt** (DeepSeek-V4-Flash, reasoning off): extract the main theme as one concise
phrase, 3–8 keywords and 2–5 key phrases, all in Persian and grounded in the poem,
returned as JSON. The full prompt is in `ganjoor/05_enrich.py`.

## Missing values

`meter` and `rhyme_letters` come from Ganjoor unchanged. Nothing was guessed or filled in, so a
null means Ganjoor has no label. The nulls break down as follows:

| | `meter` | `rhyme_letters` |
|---|---:|---:|
| verse texts with a label | **87,364 of 126,145 (69.3%)** | **91,882 of 126,145 (72.8%)** |
| null because the text is prose (`content_type == "Prose"`) | 5,343 | 5,275 |
| null because the text is a *masnavi* | n/a | 13,364 |
| null because Ganjoor has not labelled any of that poet's works yet | 18,413 (86 poets) | 16,925 (96 poets)* |
| null for some poems of a poet whose other poems are labelled | 20,368 | 3,974 |
| other (`Unknown` content type) | 2 | 1 |
| **total null** | **44,126** | **39,539** |

\*not counting their masnavis, which are in the row above.

- **Prose** has neither a meter nor a rhyme.
- **Masnavi** rhymes couplet by couplet (aa bb cc …), so there is no single rhyme for the
  poem; a null is the correct value. Only 199 masnavis carry a rhyme label. Leave masnavis out
  and 81.4% of verse texts have a rhyme label.
- **Unlabelled poets.** Ganjoor's labels are incomplete for some collections, and for 86 poets
  no poem has a meter label yet (the largest: Safi Alishah, 1,894 poems; Sayyida-ye Nasafi,
  1,078; Fayyaz Lahiji, 940). These nulls reflect the state of the labelling, not anything
  about the poems themselves.

The major poets are well covered:

| poet | verse texts | with `meter` | with `rhyme_letters` |
|---|---:|---:|---:|
| Saeb Tabrizi | 9,874 | 93.8% | 98.6% |
| Rumi | 6,252 | 98.5% | 83.0% |
| Attar | 4,917 | 100% | 64.9%† |
| Jami | 3,379 | 87.0% | 69.0%† |
| Saadi | 1,971 | 81.1% | 67.8%† |
| Ferdowsi | 778 | 100% | 0%† |
| Hafez | 695 | 90.6% | 89.9% |
| Vahshi Bafqi | 651 | 100% | 84.0% |
| Khayyam | 391 | 82.1% | 82.1% |
| Baba Taher | 368 | 100% | 100% |

†mostly masnavis (the whole Shahnameh, for Ferdowsi), where no single rhyme exists.

The same holds for the LLM annotations. `theme` is null for 15,625 texts: 5,352 prose or
`Unknown`, 10,190 verse texts longer than 30 couplets (outside the annotation scope), and only
77 in-scope poems where the model's answer could not be parsed. `keywords` and `key_phrases`
are missing in a further 4 and 61 annotated poems.

## Left out

Texts by poets who died in 1375 AH (~1955 CE) or later may still be under copyright and are
not included: Shahriar, Rahi Mo'ayyeri, Khalilollah Khalili, Afsar ol-Moluk Ameli, Ayati
Birjandi, Saghir Esfahani, Ali Ashtari, Saber Hamedani (1,587 texts).

## License

Annotations and corrected labels: CC BY 4.0. Poem texts: from Ganjoor, by poets in the public
domain; please credit Ganjoor when you reuse them.
