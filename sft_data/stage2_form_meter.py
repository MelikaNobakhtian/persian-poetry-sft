"""
Stage 2: add قالب (from Sections[].PoemFormat, authoritative) and normalized
وزن to every poem in poems_unified_stage1.jsonl.

Also cross-checks the PoemFormat mapping against ganjoor.csv (the paper's
1,024-poem curated PPL-baseline set) as a free accuracy check on known-good
labels, matched by normalized first-couplet text.

Output: poems_unified_stage2.jsonl (superset of stage1's fields).
"""
import json, os, re, csv, collections
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, REGISTRY_DIR, REPO, BASE_MODEL  # noqa: E402

ROOT = str(GANJOOR_DIR)
STAGE1_PATH = str(WORK_DIR / "poems_unified_stage1.jsonl")
# optional sanity check: the paper's 1,024 human reference poems (CSV: poem, poet, form, ...)
GANJOOR_CSV = _os.environ.get("GANJOOR_CSV", "")
OUT_PATH = str(WORK_DIR / "poems_unified_stage2.jsonl")

# Sections[].PoemFormat -> (form_fa, form_key). Only these 7 have a builder
# in the notebook; everything else (Generic, MultiBand, TarkibBand, Mosammat*,
# TarjeeBand, Mostazad, RobaeeMostazad, ChaharPare, ...) has no template and
# is dropped (form_key = None).
FORMAT_MAP = {
    "Ghazal": ("غزل", "ghazal"),
    "Robaee": ("رباعی", "rubai"),
    "Masnavi": ("مثنوی", "masnavi"),
    "Ghete": ("قطعه", "qeteh"),
    "Ghaside": ("قصیده", "qasideh"),
    "Takbeyt": ("تک‌بیت", "takbeyt"),
    "Dobeyti": ("دوبیتی", "dobayti"),
}

# The notebook's _FOOT_PATTERN feet (11) -- anything using a foot outside this
# set can't be rendered through build_instruction_prompt's feet block.
KNOWN_FEET = {"فعولن", "فعل", "مفاعیلن", "مفاعلن", "فعلاتن", "فعلن",
              "مفعول", "فاعلات", "مفاعیل", "فاعلن", "فاعلاتن"}


def normalize_meter(meter_raw):
    if not meter_raw:
        return None
    return re.sub(r"\s+", " ", meter_raw.split("(")[0]).strip()


def has_foot_table(meter_norm):
    if not meter_norm:
        return False
    return all(f in KNOWN_FEET for f in meter_norm.split())


def build_poem_format_index():
    """poem_id -> PoemFormat string, from Sections[0] (or first section that has one)."""
    idx = {}
    poets_dir = os.path.join(ROOT, "poets")
    for dp, dn, fns in os.walk(poets_dir):
        for fn in fns:
            if not fn.endswith(".json") or fn in ("_cat.json", "poet.json"):
                continue
            try:
                d = json.load(open(os.path.join(dp, fn), encoding="utf-8"))
            except Exception:
                continue
            if d.get("ContentType") != "Verse":
                continue
            pid = d.get("Id")
            secs = d.get("Sections") or []
            pf = None
            for s in secs:
                if s.get("PoemFormat"):
                    pf = s["PoemFormat"]
                    break
            idx[pid] = pf
    return idx


def norm_text(s):
    if not s:
        return ""
    s = re.sub(r"[ً-ٰٟـ]", "", s)
    s = s.replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"[‌\s]+", " ", s).strip()
    s = re.sub(r"[^\w\s]", "", s)
    return s


def load_ganjoor_csv_labels(stage1_first_couplet_idx):
    """Match ganjoor.csv rows to poem_id by normalized first-couplet text.
    Returns list of (poem_id, csv_form_fa)."""
    matches = []
    if not GANJOOR_CSV or not os.path.exists(GANJOOR_CSV):
        print("      (GANJOOR_CSV not set -- cross-check skipped)")
        return matches
    with open(GANJOOR_CSV, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) < 3:
                continue
            poem_text, _poet, ghalb = row[0], row[1], row[2]
            lines = [l for l in poem_text.split("\n") if l.strip()]
            if len(lines) < 2:
                continue
            key = norm_text(lines[0] + " " + lines[1])
            pid = stage1_first_couplet_idx.get(key)
            if pid is not None:
                matches.append((pid, ghalb))
    return matches


def main():
    print("[1/4] building PoemFormat index from ganjoor-data (full corpus walk)...")
    poem_format = build_poem_format_index()
    print(f"      indexed {len(poem_format)} poems")

    print("[2/4] loading stage1 output + building first-couplet index for ganjoor.csv match...")
    stage1_rows = []
    first_couplet_idx = {}
    with open(STAGE1_PATH, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            stage1_rows.append(d)
            if d["couplets_text"]:
                r0, l0 = d["couplets_text"][0]
                first_couplet_idx[norm_text(r0 + " " + l0)] = d["poem_id"]
    print(f"      {len(stage1_rows)} stage1 rows")

    print("[3/4] cross-checking PoemFormat mapping against ganjoor.csv (paper's 1024-poem set)...")
    csv_matches = load_ganjoor_csv_labels(first_couplet_idx)
    agree = disagree = 0
    disagreements = []
    for pid, csv_form_fa in csv_matches:
        pf = poem_format.get(pid)
        mapped = FORMAT_MAP.get(pf)
        mapped_fa = mapped[0] if mapped else None
        csv_form_fa_norm = csv_form_fa.replace("‌", "").replace(" ", "")  # "تک بیت" vs "تک‌بیت"
        mapped_fa_norm = (mapped_fa or "").replace("‌", "").replace(" ", "")
        if mapped_fa_norm == csv_form_fa_norm:
            agree += 1
        else:
            disagree += 1
            disagreements.append((pid, pf, mapped_fa, csv_form_fa))
    print(f"      matched to ganjoor.csv: {len(csv_matches)}  agree: {agree}  disagree: {disagree}")
    for pid, pf, mapped_fa, csv_fa in disagreements[:10]:
        print(f"        DISAGREE poem_id={pid} PoemFormat={pf!r} mapped={mapped_fa!r} csv={csv_fa!r}")

    print("[4/4] writing poems_unified_stage2.jsonl...")
    form_counts = collections.Counter()
    unmapped_pf_counts = collections.Counter()
    usable = 0
    instr_usable_by_form = collections.Counter()
    total_by_form = collections.Counter()

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for d in stage1_rows:
            pid = d["poem_id"]
            pf = poem_format.get(pid)
            mapped = FORMAT_MAP.get(pf)
            form_fa, form_key = mapped if mapped else (None, None)
            if form_key is None and pf:
                unmapped_pf_counts[pf] += 1

            meter_norm = normalize_meter(d.get("meter_raw"))
            foot_ok = has_foot_table(meter_norm)
            usable_for_training = form_key is not None and meter_norm is not None

            d["poem_format_raw"] = pf
            d["form_fa"] = form_fa
            d["form_key"] = form_key
            d["meter_norm"] = meter_norm
            d["meter_has_foot_table"] = foot_ok
            d["usable_for_training"] = usable_for_training

            if form_key:
                total_by_form[form_key] += 1
                if usable_for_training:
                    form_counts[form_key] += 1
                    usable += 1
                    if foot_ok:
                        instr_usable_by_form[form_key] += 1

            out.write(json.dumps(d, ensure_ascii=False) + "\n")

    print()
    print(f"total poems written: {len(stage1_rows)}")
    print(f"usable_for_training (has form_key AND meter): {usable}")
    print()
    print(f"{'form_key':<10}{'total(w/ format)':>18}{'usable':>10}{'instr_usable':>14}")
    for fk in ["ghazal", "rubai", "masnavi", "qeteh", "qasideh", "takbeyt", "dobayti"]:
        print(f"{fk:<10}{total_by_form[fk]:>18}{form_counts[fk]:>10}{instr_usable_by_form[fk]:>14}")
    print()
    print("unmapped PoemFormat values dropped (no builder):")
    for k, v in unmapped_pf_counts.most_common():
        print(f"  {v:7d}  {k}")
    print()
    print(f"[output] {OUT_PATH}")


if __name__ == "__main__":
    main()
