"""EDA step 3: aggregate poems_flat.csv into global, per-poet and per-book statistics
(global_stats.json, poet_overall.csv, poet_book_stats.csv)."""
import csv, statistics as st, json
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR  # noqa: E402
from collections import defaultdict, Counter

OUT = str(WORK_DIR / "eda")

rows = []
with open(f"{OUT}/poems_flat.csv", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        row["couplets"] = int(row["couplets"])
        row["has_meter"] = row["has_meter"] == "True"
        rows.append(row)

def stats(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return dict(n=0, min=0, max=0, mean=0, median=0, stdev=0, total=0)
    return dict(
        n=n, min=vals[0], max=vals[-1],
        mean=round(sum(vals)/n, 2),
        median=round(st.median(vals), 2),
        stdev=round(st.pstdev(vals), 2) if n > 1 else 0,
        total=sum(vals),
    )

# ---- per poet overall ----
by_poet = defaultdict(list)
poet_nick = {}
for row in rows:
    by_poet[row["poet_slug"]].append(row)
    poet_nick[row["poet_slug"]] = row["poet_nick"]

poet_overall = {}
for slug, rws in by_poet.items():
    couplet_vals = [r["couplets"] for r in rws]
    n_meter = sum(1 for r in rws if r["has_meter"])
    meters_used = Counter(r["meter_rhythm"] for r in rws if r["has_meter"])
    s = stats(couplet_vals)
    poet_overall[slug] = dict(
        poet_nick=poet_nick[slug],
        poems=s["n"], total_couplets=s["total"],
        min=s["min"], max=s["max"], mean=s["mean"], median=s["median"], stdev=s["stdev"],
        with_meter=n_meter, without_meter=s["n"]-n_meter,
        pct_meter=round(100*n_meter/s["n"],1) if s["n"] else 0,
        distinct_meters=len(meters_used),
        top_meter=meters_used.most_common(1)[0][0] if meters_used else None,
    )

# ---- per poet per book ----
by_poet_book = defaultdict(list)
for row in rows:
    by_poet_book[(row["poet_slug"], row["book"])].append(row)

poet_book_stats = {}
for (slug, book), rws in by_poet_book.items():
    couplet_vals = [r["couplets"] for r in rws]
    n_meter = sum(1 for r in rws if r["has_meter"])
    s = stats(couplet_vals)
    poet_book_stats[(slug, book)] = dict(
        poet_nick=poet_nick[slug], book=book,
        poems=s["n"], total_couplets=s["total"],
        min=s["min"], max=s["max"], mean=s["mean"], median=s["median"], stdev=s["stdev"],
        with_meter=n_meter, without_meter=s["n"]-n_meter,
        pct_meter=round(100*n_meter/s["n"],1) if s["n"] else 0,
    )

# ---- global meter stats ----
all_couplets = [r["couplets"] for r in rows]
n_with_meter = sum(1 for r in rows if r["has_meter"])
n_total = len(rows)
meter_counter = Counter(r["meter_rhythm"] for r in rows if r["has_meter"])
format_counter = Counter(r["poem_format"] for r in rows)
source_counter = Counter(r["source_name"] for r in rows)

global_stats = dict(
    total_poems=n_total,
    total_poets=len(by_poet),
    total_couplets=sum(all_couplets),
    couplets_stats=stats(all_couplets),
    with_meter=n_with_meter,
    without_meter=n_total-n_with_meter,
    pct_with_meter=round(100*n_with_meter/n_total,2),
    distinct_meters=len(meter_counter),
    top_meters=meter_counter.most_common(30),
    formats=format_counter.most_common(50),
    zero_couplet_poems=sum(1 for c in all_couplets if c==0),
)

# write outputs
with open(f"{OUT}/poet_overall.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["poet_slug","poet_nick","poems","total_couplets","min","max","mean","median","stdev","with_meter","without_meter","pct_meter","distinct_meters","top_meter"])
    for slug, s in sorted(poet_overall.items(), key=lambda x: -x[1]["poems"]):
        w.writerow([slug, s["poet_nick"], s["poems"], s["total_couplets"], s["min"], s["max"], s["mean"], s["median"], s["stdev"], s["with_meter"], s["without_meter"], s["pct_meter"], s["distinct_meters"], s["top_meter"]])

with open(f"{OUT}/poet_book_stats.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["poet_slug","poet_nick","book","poems","total_couplets","min","max","mean","median","stdev","with_meter","without_meter","pct_meter"])
    for (slug, book), s in sorted(poet_book_stats.items(), key=lambda x: (x[0][0], -x[1]["poems"])):
        w.writerow([slug, s["poet_nick"], book, s["poems"], s["total_couplets"], s["min"], s["max"], s["mean"], s["median"], s["stdev"], s["with_meter"], s["without_meter"], s["pct_meter"]])

with open(f"{OUT}/global_stats.json","w",encoding="utf-8") as f:
    json.dump(global_stats, f, ensure_ascii=False, indent=2)

print("Global:", json.dumps({k:v for k,v in global_stats.items() if k not in ("top_meters","formats")}, ensure_ascii=False, indent=2))
print("\nTop 10 formats:", format_counter.most_common(10))
print("\nTop 10 sources:", source_counter.most_common(10))
print("\nPoets:", len(poet_overall))
print("\nPoet-book combos:", len(poet_book_stats))
