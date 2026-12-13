"""
Apply the two corrections to a ganjoor-data clone, in place.

1. `Sections[].PoemFormat`: "Generic" -> "Takbeyt" for poems with exactly one couplet.
   Ganjoor files many single couplets (mofradat) as Generic; a one-couplet poem is a
   tak-beyt by definition. 4,711 poems (4,728 sections) change.
2. New top-level field `ContentType`, inserted after `CatId`:
     "Prose"   more than half of the poem's lines have Position == "Paragraph"
     "Verse"   otherwise
     "Unknown" the poem has no lines
   Result on the 2026-08-29 export: 127,731 Verse / 5,349 Prose / 4 Unknown.

Edits are textual (no re-serialisation), so `git diff` shows only these changes.
Each edited file is re-parsed and checked before it is written.

    python ganjoor/04_apply_corrections.py           # dry run: counts only
    python ganjoor/04_apply_corrections.py --apply   # write the files
"""
import json, os, sys, re
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR  # noqa: E402

ROOT = str(GANJOOR_DIR)
POETS_DIR = os.path.join(ROOT, "poets")
DRY_RUN = "--apply" not in sys.argv

CATID_PAT = re.compile(r'("CatId": -?\d+,\n)')

n_total = 0
n_format_fixed = 0
n_format_fix_anomaly = 0  # target files where PoemFormat:"Generic" count != 1
n_content_verse = 0
n_content_prose = 0
n_content_unknown = 0
n_write_errors = 0
n_anchor_missing = 0

for poet_slug in sorted(os.listdir(POETS_DIR)):
    poet_path = os.path.join(POETS_DIR, poet_slug)
    if not os.path.isdir(poet_path):
        continue
    for dirpath, dirnames, filenames in os.walk(poet_path):
        for fn in filenames:
            if not fn.endswith(".json") or fn in ("_cat.json", "poet.json"):
                continue
            fpath = os.path.join(dirpath, fn)
            with open(fpath, encoding="utf-8") as f:
                raw = f.read()

            try:
                d = json.loads(raw)
            except Exception as e:
                print(f"PARSE ERROR {fpath}: {e}", file=sys.stderr)
                n_write_errors += 1
                continue

            n_total += 1

            # ---- decide couplet count (verse-derived, matches earlier corrected method) ----
            verses = d.get("Verses") or []
            cidx = set(v.get("CoupletIndex") for v in verses if v.get("CoupletIndex") is not None)
            couplets = len(cidx) if cidx else (len(verses) if verses else 0)

            # ---- decide ContentType ----
            n_lines = len(verses)
            n_para = sum(1 for v in verses if v.get("Position") == "Paragraph")
            if n_lines == 0:
                content_type = "Unknown"
                n_content_unknown += 1
            elif n_para / n_lines > 0.5:
                content_type = "Prose"
                n_content_prose += 1
            else:
                content_type = "Verse"
                n_content_verse += 1

            new_text = raw

            # ---- edit 1: PoemFormat Generic -> Takbeyt for single-couplet poems ----
            sections = d.get("Sections") or []
            needs_fix = any(s.get("PoemFormat") == "Generic" for s in sections) and couplets == 1
            if needs_fix:
                occurrences = new_text.count('"PoemFormat": "Generic"')
                if occurrences == 0:
                    n_format_fix_anomaly += 1
                    print(f"ANOMALY (0 occurrences) {fpath}", file=sys.stderr)
                else:
                    if occurrences > 1:
                        n_format_fix_anomaly += 1
                        print(f"ANOMALY ({occurrences} occurrences) {fpath}", file=sys.stderr)
                    new_text = new_text.replace('"PoemFormat": "Generic"', '"PoemFormat": "Takbeyt"')
                    n_format_fixed += 1

            # ---- edit 2: insert ContentType field after CatId ----
            m = CATID_PAT.search(new_text)
            if not m:
                n_anchor_missing += 1
                print(f"NO ANCHOR {fpath}", file=sys.stderr)
                continue
            insert = f'  "ContentType": "{content_type}",\n'
            new_text = new_text[:m.end()] + insert + new_text[m.end():]

            # ---- validate resulting JSON parses and matches expected values ----
            try:
                check = json.loads(new_text)
            except Exception as e:
                print(f"POST-EDIT PARSE ERROR {fpath}: {e}", file=sys.stderr)
                n_write_errors += 1
                continue
            if check.get("ContentType") != content_type:
                print(f"VALIDATION FAIL (ContentType) {fpath}", file=sys.stderr)
                n_write_errors += 1
                continue
            if needs_fix:
                secs2 = check.get("Sections") or []
                if not all(s.get("PoemFormat") != "Generic" for s in secs2 if fpath):
                    pass  # checked below more precisely
                still_generic = any(s.get("PoemFormat") == "Generic" for s in secs2) and couplets == 1
                if still_generic:
                    print(f"VALIDATION FAIL (PoemFormat still Generic) {fpath}", file=sys.stderr)
                    n_write_errors += 1
                    continue

            if not DRY_RUN:
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(new_text)

print("=" * 60)
print(f"mode: {'DRY RUN (no files written)' if DRY_RUN else 'APPLIED'}")
print(f"total poems scanned:        {n_total}")
print(f"PoemFormat Generic->Takbeyt fixed: {n_format_fixed}")
print(f"PoemFormat anomalies:       {n_format_fix_anomaly}")
print(f"ContentType = Verse:        {n_content_verse}")
print(f"ContentType = Prose:        {n_content_prose}")
print(f"ContentType = Unknown:      {n_content_unknown}")
print(f"anchor missing (skipped):   {n_anchor_missing}")
print(f"write/validation errors:    {n_write_errors}")
