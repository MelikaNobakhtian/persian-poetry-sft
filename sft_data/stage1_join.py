"""
Stage 1 of the SFT dataset pipeline: join enrichment_output.jsonl to ganjoor-data
and rebuild poem text from Verses[] (never Sections[].PlainText -- PlainText drops
ZWNJ, see the plan doc for the measured comparison).

Does NOT derive قالب or normalize وزن -- that's Stage 2, reviewed separately.
Carries the raw ingredients Stage 2 needs (leaf catalog title, raw meter string,
RhymeLetters) without processing them yet.

Output: poems_unified_stage1.jsonl, one JSON object per line.
"""
import json, os, re, hashlib
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, REGISTRY_DIR, REPO, BASE_MODEL  # noqa: E402

ROOT = str(GANJOOR_DIR)
ENRICH_PATH = _os.environ.get("ENRICH_PATH", str(WORK_DIR / "enrichment_output.jsonl"))
OUT_PATH = str(WORK_DIR / "poems_unified_stage1.jsonl")

FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")
HARAKAT_RE = re.compile(r"[ً-ٰٟـ]")  # tanwin/fatha.../sukun/shadda + tatweel


def load_enrichment():
    """poem_id -> {theme, keywords, key_phrases}. Skips error!=null and unparseable rows."""
    out = {}
    n_total = n_err = n_unparseable = 0
    with open(ENRICH_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            r = json.loads(line)
            if r.get("error") is not None:
                n_err += 1
                continue
            raw = (r.get("raw_content") or "").strip()
            stripped = FENCE_RE.sub("", raw).strip()
            try:
                obj = json.loads(stripped)
            except Exception:
                n_unparseable += 1
                continue
            if not isinstance(obj, dict):
                n_unparseable += 1
                continue
            out[r["poem_id"]] = {
                "theme": obj.get("theme") if isinstance(obj.get("theme"), str) else None,
                "keywords": obj.get("keywords") if isinstance(obj.get("keywords"), list) else None,
                "key_phrases": obj.get("key_phrases") if isinstance(obj.get("key_phrases"), list) else None,
            }
    print(f"[enrichment] total_rows={n_total} error_rows={n_err} unparseable={n_unparseable} usable={len(out)}")
    return out


def strip_harakat(s):
    if not s:
        return s
    return HARAKAT_RE.sub("", s)


def build_couplets_text(verses):
    """Pair Verses[] by CoupletIndex + Position (Right=first hemistich, Left=second).
    Returns list of [hemistich1, hemistich2] in couplet order, harakat stripped,
    ZWNJ preserved."""
    by_idx = {}
    for v in verses:
        ci = v.get("CoupletIndex")
        if ci is None:
            continue
        by_idx.setdefault(ci, {})[v.get("Position")] = v.get("Text", "")
    couplets = []
    for ci in sorted(by_idx.keys()):
        pair = by_idx[ci]
        right = strip_harakat(pair.get("Right", "") or "")
        left = strip_harakat(pair.get("Left", "") or "")
        if not right and not left:
            continue
        couplets.append([right, left])
    return couplets


def text_hash(poem_text):
    """Hash on a normalized form (harakat + ZWNJ + whitespace collapsed) so
    near-duplicate cross-poet attributions still collide."""
    norm = poem_text.replace("‌", "")
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def main():
    enrichment = load_enrichment()

    # poet.json cache: poet_slug -> nickname/name
    poets_dir = os.path.join(ROOT, "poets")
    poet_names = {}
    for slug in os.listdir(poets_dir):
        pj = os.path.join(poets_dir, slug, "poet.json")
        if os.path.exists(pj):
            try:
                d = json.load(open(pj, encoding="utf-8"))
                poet_names[slug] = d.get("Nickname") or d.get("Name")
            except Exception:
                pass

    # leaf _cat.json title cache: dirpath -> Title
    cat_title = {}
    for dp, dn, fns in os.walk(poets_dir):
        if "_cat.json" in fns:
            try:
                cat_title[dp] = json.load(open(os.path.join(dp, "_cat.json"), encoding="utf-8")).get("Title")
            except Exception:
                pass

    n_seen = n_eligible = n_matched = n_written = n_empty_text = 0
    zwnj_rows = 0
    harakat_rows = 0

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for dp, dn, fns in os.walk(poets_dir):
            poet_slug = dp[len(poets_dir) + 1:].split(os.sep)[0] if dp != poets_dir else None
            for fn in fns:
                if not fn.endswith(".json") or fn in ("_cat.json", "poet.json"):
                    continue
                fpath = os.path.join(dp, fn)
                try:
                    d = json.load(open(fpath, encoding="utf-8"))
                except Exception:
                    continue
                n_seen += 1
                if d.get("ContentType") != "Verse":
                    continue
                verses = d.get("Verses") or []
                cidx = set(v.get("CoupletIndex") for v in verses if v.get("CoupletIndex") is not None)
                couplets_n = len(cidx) if cidx else len(verses)
                if not (1 <= couplets_n <= 30):
                    continue
                n_eligible += 1
                pid = d.get("Id")
                enr = enrichment.get(pid)
                if enr is None:
                    continue
                n_matched += 1

                couplets_text = build_couplets_text(verses)
                if not couplets_text:
                    n_empty_text += 1
                    continue
                poem_text = "\n".join(f"{r} ** {l}" if l else r for r, l in couplets_text)

                if "‌" in poem_text:
                    zwnj_rows += 1
                if HARAKAT_RE.search(poem_text):
                    harakat_rows += 1  # should stay 0

                book = fn[:-5] if dp == os.path.join(poets_dir, poet_slug) else \
                    dp[len(os.path.join(poets_dir, poet_slug)) + 1:].split(os.sep)[0]

                rec = {
                    "poem_id": pid,
                    "poet_slug": poet_slug,
                    "poet_name": poet_names.get(poet_slug),
                    "book": book,
                    "leaf_cat_title": cat_title.get(dp),
                    "full_url": d.get("FullUrl"),
                    "couplets": len(couplets_text),
                    "couplets_text": couplets_text,
                    "poem_text": poem_text,
                    "meter_raw": (d.get("Metre") or {}).get("Rhythm"),
                    "meter_id": (d.get("Metre") or {}).get("Id"),
                    "rhyme_raw": d.get("RhymeLetters"),
                    "poem_summary": d.get("PoemSummary"),
                    "theme": enr["theme"],
                    "keywords": enr["keywords"],
                    "key_phrases": enr["key_phrases"],
                    "text_hash": text_hash(poem_text),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1

    print(f"[corpus] files_seen={n_seen} eligible(1-30 couplets, Verse)={n_eligible}")
    print(f"[join]   matched_to_enrichment={n_matched} written={n_written} "
          f"dropped_empty_couplets={n_empty_text}")
    print(f"[zwnj]   rows containing ZWNJ: {zwnj_rows} ({100*zwnj_rows/n_written:.1f}%)")
    print(f"[harakat] rows with harakat REMAINING (should be 0): {harakat_rows}")
    print(f"[output] {OUT_PATH}")


if __name__ == "__main__":
    main()
