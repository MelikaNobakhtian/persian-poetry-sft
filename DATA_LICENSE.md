# Data license

**Created for this project, CC BY 4.0** ([license](https://creativecommons.org/licenses/by/4.0/)):

- `results/`: generated poems, scores, trajectories, summary tables
- the enrichment annotations (`theme`, `keywords`, `key_phrases`) and the corrected labels
  (`content_type`, the Generic→Takbeyt fix) in the `ganjoor-enriched` dataset
- the prompt/response formatting of the `persian-poetry-sft` dataset

**Poem texts** come from [Ganjoor](https://ganjoor.net) via
[ganjoor/ganjoor-data](https://github.com/ganjoor/ganjoor-data), which carries no explicit
license. Nearly all of the poets are centuries old and their work is in the public domain.
Poets who died in 1375 AH (~1955 CE) or later are **left out** of the published datasets,
because their work may still be under copyright (`config.recent_poets`: Shahriar, Rahi
Mo'ayyeri, Khalilollah Khalili, Afsar ol-Moluk Ameli, Ayati Birjandi, Saghir Esfahani,
Ali Ashtari, Saber Hamedani). Please credit Ganjoor when you reuse the texts.

The benchmark exemplars and completion seeds used to build prompts are not part of this repo;
`tools/get_benchmark.sh` fetches them from the Beyond Meter repository, under its own licence.

The enrichment annotations were generated with DeepSeek-V4-Flash and have not been checked by hand.
