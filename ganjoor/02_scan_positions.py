"""EDA step 2: count verse Position values (Right/Left/Paragraph/...) per poem.
A poem whose lines are mostly `Paragraph` is prose. Writes WORK_DIR/eda/position_scan.csv."""
import json, os, csv, time
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR  # noqa: E402

ROOT = str(GANJOOR_DIR)
POETS_DIR = os.path.join(ROOT, "poets")
OUT = str(WORK_DIR / "eda")
_os.makedirs(OUT, exist_ok=True)

manifest = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
poet_by_slug = {p["FullUrl"].strip("/"): p["Nickname"] for p in manifest["Poets"]}

rows = []
t0 = time.time()
for poet_slug in sorted(os.listdir(POETS_DIR)):
    poet_path = os.path.join(POETS_DIR, poet_slug)
    if not os.path.isdir(poet_path):
        continue
    poet_nick = poet_by_slug.get(poet_slug, poet_slug)
    for dirpath, dirnames, filenames in os.walk(poet_path):
        rel = os.path.relpath(dirpath, poet_path)
        for fn in filenames:
            if not fn.endswith(".json") or fn in ("_cat.json", "poet.json"):
                continue
            fpath = os.path.join(dirpath, fn)
            book = fn[:-5] if rel == "." else rel.split(os.sep)[0]
            try:
                with open(fpath, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception:
                continue

            verses = d.get("Verses") or []
            n_lines = len(verses)
            n_paragraph = sum(1 for v in verses if v.get("Position") == "Paragraph")
            n_rl = sum(1 for v in verses if v.get("Position") in ("Right", "Left"))
            has_meter = d.get("Metre") is not None

            rows.append((poet_slug, poet_nick, book, d.get("Id"), n_lines, n_paragraph, n_rl, has_meter))

print(f"poems: {len(rows)}, time: {time.time()-t0:.1f}s")

with open(f"{OUT}/position_scan.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["poet_slug","poet_nick","book","poem_id","n_lines","n_paragraph","n_rl","has_meter"])
    w.writerows(rows)
print("done")
