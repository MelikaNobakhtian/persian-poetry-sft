# Ganjoor: correction and enrichment

Scripts that turn a clone of [ganjoor/ganjoor-data](https://github.com/ganjoor/ganjoor-data)
into the [Ganjoor Enriched](https://huggingface.co/datasets/melino2000/ganjoor-enriched)
dataset. Set `GANJOOR_DIR` to the clone (default `external/ganjoor-data`).

| script | does |
|---|---|
| `01_scan_corpus.py` | one row per poem: poet, book, couplets, meter, form → `work/eda/poems_flat.csv` |
| `02_scan_positions.py` | counts each poem's line positions (`Right`/`Left` hemistichs, `Paragraph`, ...) |
| `03_aggregate_stats.py` | global, per-poet and per-book statistics (results in `stats/`) |
| `04_apply_corrections.py` | adds `ContentType` (Verse/Prose/Unknown) and relabels 1-couplet `Generic` poems as `Takbeyt`; dry run unless `--apply` |
| `05_enrich.py` | theme, 3–8 keywords and 2–5 key phrases per verse poem of 1–30 couplets, via any OpenAI-compatible API; resumable, multi-provider failover |
| `06_export_dataset.py` | writes the Hub dataset as Parquet |

**Why these corrections.** Ganjoor hosts prose works (e.g. Kimiya-ye Sa'adat, Asrar al-Towhid,
Kashf al-Asrar) next to poetry, with nothing marking which is which. Each line carries a
`Position`, though, and prose lines are `Paragraph`. A text is `Prose` when more than half of
its lines are. Ganjoor also files many single couplets (*mofradat*) as `Generic`. A poem of one
couplet is a tak-beyt by definition, so those 4,711 poems become `Takbeyt`
(`stats/generic_to_takbeyt_reclassified.csv` lists them).

**Enrichment.** `05_enrich.py` reads `providers.json` (copy `providers.example.json`); each
provider names the environment variable holding its key, so no key is stored in the repo. The
released annotations were made with DeepSeek-V4-Flash, reasoning off, at a mean of 547 tokens
(prompt + answer) per poem. 117,453 poems were annotated, and the last retry pass ended with zero failures.

**Statistics** (`stats/global_stats.json`, 2026-08-29 export): 239 poets, 133,084 texts,
1.57 M couplets; 66% carry a meter label, with 107 distinct meters. The most common is the rubai meter
(19,971 poems).
