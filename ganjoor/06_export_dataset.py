"""
Export the corrected + enriched Ganjoor corpus as one Parquet file (the Hugging Face
dataset `ganjoor-enriched`).

One row per poem in ganjoor-data. Run after 04_apply_corrections.py (for
`content_type` and the Takbeyt fix) and 05_enrich.py (for theme/keywords/key_phrases;
poems that were not enriched get nulls).

Poems by poets who died in 1375 AH (~1955 CE) or later are left out, because their
text may still be in copyright (see config.recent_poets). Pass --include-recent to keep them.

    python ganjoor/06_export_dataset.py --enrichment work/enrichment_output.jsonl \
        --out work/hf/ganjoor-enriched/data/poems.parquet
"""
import argparse, json, os, re, sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, recent_poets  # noqa: E402

import pyarrow as pa
import pyarrow.parquet as pq

FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def load_enrichment(path):
    out = {}
    if not path or not os.path.exists(path):
        print("no enrichment file -- theme/keywords/key_phrases will be null")
        return out
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("error") is not None:
            continue
        try:
            obj = json.loads(FENCE_RE.sub("", (r.get("raw_content") or "").strip()).strip())
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        kw, kp = obj.get("keywords"), obj.get("key_phrases")
        out[r["poem_id"]] = {
            "theme": obj.get("theme") if isinstance(obj.get("theme"), str) else None,
            "keywords": [str(x) for x in kw] if isinstance(kw, list) else None,
            "key_phrases": [str(x) for x in kp] if isinstance(kp, list) else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enrichment", default=str(WORK_DIR / "enrichment_output.jsonl"))
    ap.add_argument("--out", default=str(WORK_DIR / "hf" / "ganjoor-enriched" / "data" / "poems.parquet"))
    ap.add_argument("--include-recent", action="store_true")
    args = ap.parse_args()

    enrich = load_enrichment(args.enrichment)
    skip = set() if args.include_recent else recent_poets()
    print("left out (recent poets):", sorted(skip))

    poets_dir = Path(GANJOOR_DIR) / "poets"
    names = {p.parent.name: json.loads(p.read_text(encoding="utf-8")).get("Nickname")
             for p in poets_dir.glob("*/poet.json")}

    rows, n_skipped = [], 0
    for path in sorted(poets_dir.rglob("*.json")):
        if path.name in ("poet.json", "_cat.json"):
            continue
        slug = path.relative_to(poets_dir).parts[0]
        if slug in skip:
            n_skipped += 1
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        verses = sorted(d.get("Verses") or [], key=lambda v: v.get("VOrder") or 0)
        sections = d.get("Sections") or []
        couplet_idx = {v.get("CoupletIndex") for v in verses if v.get("CoupletIndex") is not None}
        metre = d.get("Metre") or {}
        e = enrich.get(d.get("Id"), {})
        rows.append({
            "poem_id": d.get("Id"),
            "poet_slug": slug,
            "poet": names.get(slug),
            "title": d.get("Title"),
            "full_title": d.get("FullTitle"),
            "url": "https://ganjoor.net" + (d.get("FullUrl") or ""),
            "content_type": d.get("ContentType"),
            "poem_format": sections[0].get("PoemFormat") if sections else None,
            "section_formats": [s.get("PoemFormat") for s in sections],
            "meter": metre.get("Rhythm"),
            "rhyme_letters": d.get("RhymeLetters"),
            "n_couplets": len(couplet_idx),
            "text": "\n".join(v.get("Text", "") for v in verses),
            "verse_positions": [v.get("Position") for v in verses],
            "theme": e.get("theme"),
            "keywords": e.get("keywords"),
            "key_phrases": e.get("key_phrases"),
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.out, compression="zstd")
    n_enriched = sum(r["theme"] is not None for r in rows)
    print(f"wrote {len(rows):,} poems ({n_enriched:,} enriched, {n_skipped:,} left out) -> {args.out}")


if __name__ == "__main__":
    main()
