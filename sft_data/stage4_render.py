"""
Stage 4: render poems_{train,val}.jsonl into SFT samples by calling the
benchmark's own build_*_prompt() functions.

Key conventions (verified against examples.json / completion_seeds.json):
  * hemistichs are joined with "\n", ONE PER LINE, no blank lines, no "**".
    (stage1's `poem_text` field uses " ** " and must NOT be used for prompts.)
  * length band = the WHOLE poem's beyt count, even for completion (the template
    says "compose an N-beyt poem ... the first beyt is given ... write the rest").
  * completion seed = the poem's OWN first beyt (first hemistich for تک‌بیت),
    injected via a one-entry index so the notebook's builder is used unchanged.

Outputs: sft_train.jsonl, sft_val.jsonl, stage4_samples.txt (eyeball file)
"""
import json, os, sys, random, collections, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as bp
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, REGISTRY_DIR, REPO, BASE_MODEL  # noqa: E402


DIR = str(WORK_DIR)
STRATEGIES = ["zero_shot", "instruction", "one_shot", "completion"]

# §9 targets, دوبیتی trimmed 1500 -> 1200 to free its 75 val poems
TARGETS = {"ghazal":15000, "rubai":9000, "masnavi":7500, "qeteh":7000,
           "qasideh":6000, "takbeyt":4000, "dobayti":1200}
PER_METER_CAP = 0.30       # no meter may exceed this share of a form's samples
SEED = 0


def hemistichs(rec):
    out = []
    for pair in rec["couplets_text"]:
        for h in pair:
            if h and h.strip():
                out.append(h.strip())
    return out


def poem_text(rec, max_lines=None):
    """Benchmark convention: one hemistich per line."""
    hs = hemistichs(rec)
    if max_lines:
        hs = hs[:max_lines]
    return "\n".join(hs)


# examples.json exemplars are at most 10 hemistich-lines (5 beyts), median 10.
# Corpus-drawn exemplars must match that, or training shows the model exemplars
# far longer than anything it meets at eval (measured: 38.4% exceeded it, up to
# 71 lines) and inflates sequence length for no benefit -- the exemplar exists
# only to demonstrate form/meter/rhyme, which 5 beyts already does.
EXEMPLAR_MAX_LINES = 10


def length_band(form_key, n):
    """Use the eval band containing n; else synthesize one of the same width."""
    cfg = bp.POEM_FORMS[form_key]
    if cfg.get("fixed_lines") is not None:
        return cfg["fixed_lines"], cfg["fixed_lines"]
    bands = cfg.get("lengths") or []
    for lo, hi in bands:
        if lo <= n <= hi:
            return lo, hi
    w = (bands[0][1] - bands[0][0] + 1) if bands else 3
    lo = max(1, n - (w - 1) // 2)
    return lo, lo + w - 1


def make_spec(rec):
    lo, hi = length_band(rec["form_key"], rec["couplets"])
    cfg = bp.POEM_FORMS[rec["form_key"]]
    return {
        "form_key": rec["form_key"],
        "form_name": cfg["name_fa"],
        "theme": rec["theme"],
        "meter": rec["meter_norm"],
        "length_type": "fixed" if cfg.get("fixed_lines") is not None else "range",
        "length_low": lo, "length_high": hi,
        "poem_id": rec["poem_id"],
    }


def pick_exemplar(rec, by_cell, rng):
    """Same form+meter, keyword-disjoint subject, different rhyme, prefer other poet."""
    cands = by_cell.get((rec["form_key"], rec["meter_norm"]), [])
    if len(cands) < 2:
        return None
    kw = set(rec.get("keywords") or [])
    rhyme = rec.get("rhyme_raw")
    pool = [c for c in cands if c["poem_id"] != rec["poem_id"]]
    if not pool:
        return None
    rng.shuffle(pool)
    best, best_overlap = None, None
    for c in pool[:60]:                      # bounded scan
        if rhyme and c.get("rhyme_raw") == rhyme:
            continue
        ov = len(kw & set(c.get("keywords") or []))
        if ov == 0 and c["poet_slug"] != rec["poet_slug"]:
            return c                          # ideal
        if best_overlap is None or ov < best_overlap:
            best, best_overlap = c, ov
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(SEED)
    src = os.path.join(DIR, f"poems_{args.split}.jsonl")
    recs = [json.loads(l) for l in open(src, encoding="utf-8")]
    if args.limit:
        recs = recs[: args.limit]
    print(f"loaded {len(recs):,} poems from {os.path.basename(src)}")

    by_form = collections.defaultdict(list)
    by_cell = collections.defaultdict(list)
    for r in recs:
        by_form[r["form_key"]].append(r)
        by_cell[(r["form_key"], r["meter_norm"])].append(r)

    # val gets a proportional slice of the train targets so it stays cheap
    scale = 1.0 if args.split == "train" else 0.0
    samples, stats = [], collections.Counter()
    skipped = collections.Counter()

    for fk, pool in by_form.items():
        if args.split == "train":
            target_total = TARGETS[fk]
        else:
            target_total = len(pool) * len(STRATEGIES)   # val: render everything
        per_strategy = target_total // len(STRATEGIES)

        # per-meter cap
        cap = max(1, int(per_strategy * PER_METER_CAP))
        meters = collections.Counter(r["meter_norm"] for r in pool)
        # "monometric by construction" = one meter dominates the form (رباعی,
        # دوبیتی). Capping those would discard poems for no diversity gain.
        top_share = meters.most_common(1)[0][1] / len(pool)
        monometric = top_share > 0.60

        for strat in STRATEGIES:
            chosen, used_meter = [], collections.Counter()
            order = pool[:]
            rng.shuffle(order)
            # cycle the pool until the per-strategy target is met (reuse allowed
            # across strategies; within a strategy each poem is used once)
            for r in order:
                if len(chosen) >= per_strategy:
                    break
                if strat == "instruction" and not bp.ensure_meter_info(r["meter_norm"]):
                    skipped[(fk, strat, "no_foot_table")] += 1
                    continue
                if not monometric and used_meter[r["meter_norm"]] >= cap:
                    skipped[(fk, strat, "meter_cap")] += 1
                    continue
                chosen.append(r)
                used_meter[r["meter_norm"]] += 1

            for r in chosen:
                spec = make_spec(r)
                hs = hemistichs(r)
                exemplar_id = None
                try:
                    if strat == "one_shot":
                        ex = bp.EXAMPLE_INDEX.get((r["form_key"], r["meter_norm"]))
                        if ex and ex["poem"].strip() != poem_text(r):
                            sysp, userp = bp.build_one_shot_prompt(
                                spec, bp.POEM_FORMS, bp.EXAMPLE_INDEX, strict=True)
                            exemplar_id = ex.get("example_id")
                        else:
                            cand = pick_exemplar(r, by_cell, rng)
                            if cand is None:
                                skipped[(fk, strat, "no_exemplar")] += 1
                                continue
                            idx = {(r["form_key"], bp.NS["_norm_meter"](r["meter_norm"])):
                                   {"example_id": f"train_{cand['poem_id']}",
                                    "poem": poem_text(cand, EXEMPLAR_MAX_LINES),
                                    "source": "corpus"}}
                            sysp, userp = bp.build_one_shot_prompt(
                                spec, bp.POEM_FORMS, idx, strict=True)
                            exemplar_id = f"train_{cand['poem_id']}"
                        target = poem_text(r)

                    elif strat == "completion":
                        if r["form_key"] == "takbeyt":
                            seed_txt, target = hs[0], "\n".join(hs[1:])
                        else:
                            seed_txt, target = "\n".join(hs[:2]), "\n".join(hs[2:])
                        if not target.strip():
                            skipped[(fk, strat, "no_continuation")] += 1
                            continue
                        idx = {(r["form_key"],
                                bp.NS["_norm_meter"](r["meter_norm"]),
                                bp.NS["_norm_text"](r["theme"])):
                               {"seed_id": f"train_{r['poem_id']}", "poem": seed_txt}}
                        sysp, userp = bp.build_completion_prompt(spec, bp.POEM_FORMS, idx)

                    else:
                        sysp, userp = bp.build_prompt(strat, spec)
                        target = poem_text(r)
                except Exception as e:
                    skipped[(fk, strat, f"error:{type(e).__name__}")] += 1
                    continue

                samples.append({
                    "sample_id": f"{strat[:2]}_{r['poem_id']}",
                    "poem_id": r["poem_id"], "strategy": strat,
                    "form_key": fk, "meter": r["meter_norm"], "theme": r["theme"],
                    "length_low": spec["length_low"], "length_high": spec["length_high"],
                    "couplets": r["couplets"], "exemplar_id": exemplar_id,
                    "messages": [
                        {"role": "system", "content": sysp},
                        {"role": "user", "content": userp},
                        {"role": "assistant", "content": target},
                    ],
                    "split": args.split,
                })
                stats[(fk, strat)] += 1

    out = os.path.join(DIR, f"sft_{args.split}.jsonl")
    rng.shuffle(samples)
    with open(out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nwrote {len(samples):,} samples -> {os.path.basename(out)}\n")
    print(f"{'form':<9}" + "".join(f"{s:>13}" for s in STRATEGIES) + f"{'total':>9}")
    for fk in sorted(by_form, key=lambda k: -sum(stats[(k, s)] for s in STRATEGIES)):
        row = [stats[(fk, s)] for s in STRATEGIES]
        print(f"{fk:<9}" + "".join(f"{v:>13,}" for v in row) + f"{sum(row):>9,}")
    tot = [sum(stats[(fk, s)] for fk in by_form) for s in STRATEGIES]
    print(f"{'TOTAL':<9}" + "".join(f"{v:>13,}" for v in tot) + f"{sum(tot):>9,}")

    if skipped:
        print("\nskipped:")
        for (fk, st, why), n in sorted(skipped.items(), key=lambda x: -x[1])[:12]:
            print(f"  {n:>6}  {fk}/{st}: {why}")


if __name__ == "__main__":
    main()
