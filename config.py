"""Paths shared by every script. Override any of them with environment variables.

    GANJOOR_DIR    a clone of https://github.com/ganjoor/ganjoor-data (see ganjoor/README.md)
    BENCHMARK_DIR  a clone of the evaluation benchmark repo (tools/get_benchmark.sh)
    WORK_DIR     where intermediate and output files are written (default: ./work)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
GANJOOR_DIR = Path(os.environ.get("GANJOOR_DIR", REPO / "external" / "ganjoor-data"))
WORK_DIR = Path(os.environ.get("WORK_DIR", REPO / "work"))
# The evaluation benchmark (prompts' exemplars and seeds, scorers) lives in its own repo:
# https://github.com/MelikaNobakhtian/persian-poetry-llm  -- fetch it with tools/get_benchmark.sh
BENCHMARK_DIR = Path(os.environ.get("BENCHMARK_DIR", REPO / "external" / "persian-poetry-llm"))
REGISTRY_DIR = BENCHMARK_DIR / "data" / "generation_config"   # exemplars + completion seeds

BASE_MODEL = "Qwen/Qwen3-8B"

WORK_DIR.mkdir(parents=True, exist_ok=True)


# Poets who died in 1375 AH (lunar) / ~1955 CE or later may still be in copyright
# (life + 70 years). Their text is left out of the published datasets; the model
# itself was trained with them (379 of 72,501 training poems).
RECENT_DEATH_CUTOFF_LH = 1375


def recent_poets(ganjoor_dir=None, cutoff=RECENT_DEATH_CUTOFF_LH):
    """Slugs of poets whose DeathYearInLHijri >= cutoff (per ganjoor-data poet.json)."""
    import json
    poets_dir = Path(ganjoor_dir or GANJOOR_DIR) / "poets"
    out = set()
    for pj in poets_dir.glob("*/poet.json"):
        if (json.loads(pj.read_text(encoding="utf-8")).get("DeathYearInLHijri") or 0) >= cutoff:
            out.add(pj.parent.name)
    return out
