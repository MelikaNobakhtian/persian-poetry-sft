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
| `meter` | Ganjoor's meter label, e.g. `مفاعیلن مفاعیلن مفاعیلن مفاعیلن (هزج مثمن سالم)`; null for 34% of texts |
| `rhyme_letters` | rhyme letters (قافیه) |
| `n_couplets` | |
| `text` | one line per hemistich (verse) or paragraph (prose), with Ganjoor's diacritics |
| `verse_positions` | per line: `Right` / `Left` (first / second hemistich), `Paragraph`, ... |
| `theme`, `keywords`, `key_phrases` | LLM annotations (null if not annotated) |

**Annotation prompt** (DeepSeek-V4-Flash, reasoning off): extract the main theme as one concise
phrase, 3–8 keywords and 2–5 key phrases, all in Persian and grounded in the poem,
returned as JSON. The full prompt is in `ganjoor/05_enrich.py`.

## Left out

Texts by poets who died in 1375 AH (~1955 CE) or later may still be under copyright and are
not included: Shahriar, Rahi Mo'ayyeri, Khalilollah Khalili, Afsar ol-Moluk Ameli, Ayati
Birjandi, Saghir Esfahani, Ali Ashtari, Saber Hamedani (1,587 texts).

## License

Annotations and corrected labels: CC BY 4.0. Poem texts: from Ganjoor, by poets in the public
domain; please credit Ganjoor when you reuse them.
