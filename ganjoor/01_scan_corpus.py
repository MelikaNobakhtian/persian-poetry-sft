"""EDA step 1: flatten every poem in ganjoor-data to one CSV row
(poet, book, couplets, meter, PoemFormat, ...). Writes WORK_DIR/eda/poems_flat.csv."""
import json, os, csv, sys, time
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR  # noqa: E402

ROOT = str(GANJOOR_DIR)
POETS_DIR = os.path.join(ROOT, "poets")
OUT = str(WORK_DIR / "eda")
_os.makedirs(OUT, exist_ok=True)

# load poet nicknames from manifest
manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
poet_by_slug = {}
for p in manifest["Poets"]:
    slug = p["FullUrl"].strip("/")
    poet_by_slug[slug] = p["Nickname"]

rows = []  # poet_slug, poet_nick, book, poem_id, couplets, has_meter, meter_id, meter_rhythm, poem_format
errors = []

t0 = time.time()
poet_slugs = sorted(os.listdir(POETS_DIR))
n_poets = 0
for poet_slug in poet_slugs:
    poet_path = os.path.join(POETS_DIR, poet_slug)
    if not os.path.isdir(poet_path):
        continue
    n_poets += 1
    poet_nick = poet_by_slug.get(poet_slug, poet_slug)
    for dirpath, dirnames, filenames in os.walk(poet_path):
        rel = os.path.relpath(dirpath, poet_path)
        for fn in filenames:
            if not fn.endswith(".json"):
                continue
            if fn in ("_cat.json", "poet.json"):
                continue
            fpath = os.path.join(dirpath, fn)
            if rel == ".":
                book = fn[:-5]  # top-level poem file, e.g. masnavi.json -> masnavi
            else:
                book = rel.split(os.sep)[0]  # first-level subfolder e.g. ghazal
            try:
                with open(fpath, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception as e:
                errors.append((fpath, str(e)))
                continue

            sections = d.get("Sections") or []
            couplets = 0
            has_cc = False
            for s in sections:
                cc = s.get("CoupletsCount")
                if cc is not None:
                    couplets += cc
                    has_cc = True
            if not has_cc:
                verses = d.get("Verses") or []
                cidx = set(v.get("CoupletIndex") for v in verses if v.get("CoupletIndex") is not None)
                couplets = len(cidx) if cidx else len(verses)

            poem_format = None
            if sections:
                poem_format = sections[0].get("PoemFormat")

            metre = d.get("Metre")
            has_meter = metre is not None
            meter_id = metre.get("Id") if metre else None
            meter_rhythm = metre.get("Rhythm") if metre else None

            rows.append((
                poet_slug, poet_nick, book, d.get("Id"), couplets,
                has_meter, meter_id, meter_rhythm, poem_format, d.get("SourceName")
            ))

print(f"Poets processed: {n_poets}, poems: {len(rows)}, errors: {len(errors)}, time: {time.time()-t0:.1f}s", file=sys.stderr)

with open(os.path.join(OUT, "poems_flat.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["poet_slug","poet_nick","book","poem_id","couplets","has_meter","meter_id","meter_rhythm","poem_format","source_name"])
    w.writerows(rows)

if errors:
    with open(os.path.join(OUT, "errors.log"), "w", encoding="utf-8") as f:
        for fp, e in errors:
            f.write(f"{fp}\t{e}\n")

print("done")
