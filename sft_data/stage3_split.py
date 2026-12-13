"""
Stage 3: turn poems_unified_stage2.jsonl into a clean, split training pool.

Steps (each reported):
  1. keep usable_for_training (has a benchmark form_key AND a meter)
  2. structural filter  -- drop records whose form and couplet count contradict
     each other (3-beyt "qasideh", 1-couplet "masnavi", etc.)
  3. completion-seed exclusion -- drop the source poems behind the benchmark's
     60 completion seeds, so the model never trains on a (seed -> continuation)
     pair it will be tested on
  4. dedup by text_hash -- Ganjoor has genuine cross-poet duplicate attributions
  5. split by poem_id into train / val

Outputs: poems_train.jsonl, poems_val.jsonl, stage3_excluded.jsonl
"""
import json, re, os, random, collections
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, REGISTRY_DIR, REPO, BASE_MODEL  # noqa: E402

STAGE2 = str(WORK_DIR / "poems_unified_stage2.jsonl")
SEEDS = str(REGISTRY_DIR / "completion_seeds.json")
OUT_DIR = str(WORK_DIR)
# Stratified val, sized per-form from available slack (a poem feeds at most 4
# strategies, so the 49.7k sample target needs only ~12.5k distinct poems out of
# ~75.9k -- holding out more is free for every form except دوبیتی).
# دوبیتی has zero slack at its old 1,500 target, so that target is trimmed to
# 1,200 to free these 75 poems; it is the form most likely to overfit (smallest
# pool, near-monometric, maxed reuse) and therefore the one most worth watching.
VAL_PER_FORM = {
    "ghazal": 800, "rubai": 800, "masnavi": 500, "qeteh": 500,
    "takbeyt": 400, "qasideh": 300, "dobayti": 75,
}
SEED = 0

# form -> (min_couplets, max_couplets or None). Records outside this are
# structurally self-contradictory and would teach the model to ignore both the
# form and the length instruction.
STRUCTURAL = {
    "takbeyt": (1, 1),
    "rubai":   (2, 2),
    "dobayti": (2, 2),
    "ghazal":  (4, None),
    "qasideh": (10, None),
    "masnavi": (2, None),
    "qeteh":   (2, None),
}


def norm(s):
    if not s:
        return ""
    s = re.sub(r"[ً-ٰٟـ]", "", s)
    s = s.replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[‌\s]+", " ", s).strip()
    return re.sub(r"[^\w\s]", "", s)


def main():
    rows = [json.loads(l) for l in open(STAGE2, encoding="utf-8")]
    print(f"stage2 rows                         : {len(rows):,}")

    excluded = []

    # --- 1. usable ----------------------------------------------------------
    usable = [r for r in rows if r.get("usable_for_training")]
    print(f"1) usable_for_training              : {len(usable):,}"
          f"   (dropped {len(rows)-len(usable):,}: no benchmark form_key or no meter)")

    # --- 2. structural filter ----------------------------------------------
    kept, viol = [], collections.Counter()
    for r in usable:
        lo, hi = STRUCTURAL[r["form_key"]]
        c = r["couplets"]
        if c < lo or (hi is not None and c > hi):
            viol[r["form_key"]] += 1
            excluded.append({**r, "_excluded_by": "structural"})
        else:
            kept.append(r)
    print(f"2) after structural filter          : {len(kept):,}"
          f"   (dropped {sum(viol.values()):,})")
    for fk, n in viol.most_common():
        lo, hi = STRUCTURAL[fk]
        rng = f">={lo}" if hi is None else f"=={lo}" if lo == hi else f"{lo}-{hi}"
        print(f"     {fk:<9} {n:>5}  (expected couplets {rng})")

    # --- 3. completion-seed exclusion --------------------------------------
    seeds = json.load(open(SEEDS, encoding="utf-8"))
    seeds = [s for s in seeds if s.get("form_key") != "sher_no"]
    couplet_idx, hemi_idx = {}, {}
    for r in kept:
        ct = r["couplets_text"]
        if not ct:
            continue
        r0, l0 = ct[0]
        couplet_idx.setdefault(norm(r0 + " " + l0), []).append(r["poem_id"])
        hemi_idx.setdefault(norm(r0), []).append(r["poem_id"])

    seed_pids, unmatched = set(), []
    for s in seeds:
        lines = [x for x in s["poem"].split("\n") if x.strip()]
        hit = None
        if len(lines) == 1:
            hit = hemi_idx.get(norm(lines[0]))
        else:
            hit = couplet_idx.get(norm(" ".join(lines)))
        if hit:
            seed_pids.update(hit)
        else:
            unmatched.append(s["seed_id"])

    # conservative fallback for unmatched seeds: drop any poem containing the
    # seed text anywhere (not just as its opening), so an unresolved seed can't
    # silently leak through
    fallback_hits = 0
    if unmatched:
        unmatched_norm = []
        for s in seeds:
            if s["seed_id"] in unmatched:
                unmatched_norm.append(norm(" ".join(
                    x for x in s["poem"].split("\n") if x.strip())))
        for r in kept:
            if r["poem_id"] in seed_pids:
                continue
            body = norm(" ".join(f"{a} {b}" for a, b in r["couplets_text"]))
            for un in unmatched_norm:
                if un and un in body:
                    seed_pids.add(r["poem_id"]); fallback_hits += 1
                    break

    before = len(kept)
    kept2 = []
    for r in kept:
        if r["poem_id"] in seed_pids:
            excluded.append({**r, "_excluded_by": "completion_seed"})
        else:
            kept2.append(r)
    kept = kept2
    print(f"3) after completion-seed exclusion  : {len(kept):,}"
          f"   (dropped {before-len(kept):,})")
    # A seed that does not match inside `kept` is NOT necessarily a leak: matching
    # runs after the filters, so its source poem may simply have been removed
    # already. Classify each unmatched seed against the UNFILTERED stage2 set so
    # this report distinguishes "already gone" from a genuine leak.
    all_c, all_h = {}, {}
    for r in rows:
        ct = r["couplets_text"]
        if not ct:
            continue
        r0, l0 = ct[0]
        all_c.setdefault(norm(r0 + " " + l0), []).append(r)
        all_h.setdefault(norm(r0), []).append(r)
    pool_ids = {r["poem_id"] for r in kept}
    status = collections.Counter()
    for sid in unmatched:
        sd = next(x for x in seeds if x["seed_id"] == sid)
        lines = [x for x in sd["poem"].split("\n") if x.strip()]
        hits = all_h.get(norm(lines[0])) if len(lines) == 1 else all_c.get(norm(" ".join(lines)))
        if not hits:
            status["absent from stage2 entirely"] += 1
        elif any(h["poem_id"] in pool_ids for h in hits):
            status["!! STILL IN POOL (LEAK)"] += 1
        elif not hits[0].get("usable_for_training"):
            status["already dropped: not usable (no meter/form)"] += 1
        else:
            status["already dropped: structural/dedup"] += 1
    print(f"     seeds considered {len(seeds)} (sher_no removed) | "
          f"matched in pool {len(seeds)-len(unmatched)} | other {len(unmatched)}")
    for k, v in status.most_common():
        print(f"       {v:>3}  {k}")
    leaks = status.get("!! STILL IN POOL (LEAK)", 0)
    print(f"     => completion-seed leakage: {leaks} (must be 0)")

    # --- 4. dedup by text_hash ---------------------------------------------
    seen, deduped, dup = set(), [], 0
    for r in kept:
        h = r["text_hash"]
        if h in seen:
            dup += 1
            excluded.append({**r, "_excluded_by": "duplicate_text"})
            continue
        seen.add(h); deduped.append(r)
    print(f"4) after text dedup                 : {len(deduped):,}   (dropped {dup:,})")

    # --- 5. stratified split ------------------------------------------------
    random.seed(SEED)
    by_form = collections.defaultdict(list)
    for r in deduped:
        by_form[r["form_key"]].append(r)
    val, train = [], []
    print("5) stratified split (val drawn per-form from slack):")
    print(f"     {'form':<9}{'pool':>8}{'val':>7}{'train':>8}")
    for fk in sorted(by_form, key=lambda k: -len(by_form[k])):
        rows_f = by_form[fk][:]
        random.shuffle(rows_f)
        want = VAL_PER_FORM.get(fk, 0)
        if want > len(rows_f):
            print(f"     WARNING: {fk} wanted {want} val but pool is {len(rows_f)}")
            want = len(rows_f)
        val.extend(rows_f[:want]); train.extend(rows_f[want:])
        print(f"     {fk:<9}{len(rows_f):>8}{want:>7}{len(rows_f)-want:>8}")
    random.shuffle(val); random.shuffle(train)
    print(f"     {'TOTAL':<9}{len(deduped):>8}{len(val):>7}{len(train):>8}")

    for name, data in (("poems_train.jsonl", train), ("poems_val.jsonl", val)):
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "stage3_excluded.jsonl"), "w", encoding="utf-8") as f:
        for r in excluded:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- report -------------------------------------------------------------
    print("\nfinal per-form pool (train + val):")
    cnt = collections.Counter(r["form_key"] for r in deduped)
    instr = collections.Counter(r["form_key"] for r in deduped if r["meter_has_foot_table"])
    print(f"  {'form':<9}{'pool':>8}{'instr-ok':>10}{'instr%':>8}")
    for fk, n in cnt.most_common():
        print(f"  {fk:<9}{n:>8}{instr[fk]:>10}{100*instr[fk]/n:>7.0f}%")
    print(f"  {'TOTAL':<9}{len(deduped):>8}{sum(instr.values()):>10}"
          f"{100*sum(instr.values())/len(deduped):>7.0f}%")

    # leakage assertions
    tr_ids, va_ids = {r["poem_id"] for r in train}, {r["poem_id"] for r in val}
    tr_h, va_h = {r["text_hash"] for r in train}, {r["text_hash"] for r in val}
    print("\nassertions:")
    print(f"  train ∩ val by poem_id  : {len(tr_ids & va_ids)}  (must be 0)")
    print(f"  train ∩ val by text_hash: {len(tr_h & va_h)}  (must be 0)")
    print(f"  seed poems in train     : {len(tr_ids & seed_pids)}  (must be 0)")
    print(f"  seed poems in val       : {len(va_ids & seed_pids)}  (must be 0)")


if __name__ == "__main__":
    main()
