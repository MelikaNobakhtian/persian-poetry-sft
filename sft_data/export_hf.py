"""
Export the SFT samples (stage 4 output) as Parquet for the Hugging Face dataset
`persian-poetry-sft`.

Samples whose target poem, or whose one-shot exemplar, is by a poet who died in
1375 AH (~1955 CE) or later are left out (see config.recent_poets); the model was
trained on the full set, so the published set is ~0.5% smaller.

    python sft_data/export_hf.py --out-dir work/hf/persian-poetry-sft/data
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import WORK_DIR, recent_poets  # noqa: E402

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(WORK_DIR))
    ap.add_argument("--out-dir", default=str(WORK_DIR / "hf" / "persian-poetry-sft" / "data"))
    ap.add_argument("--include-recent", action="store_true")
    args = ap.parse_args()

    recent = set() if args.include_recent else recent_poets()
    poet_of = {}
    for split in ("train", "val"):
        for line in open(os.path.join(args.work_dir, f"poems_{split}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            poet_of[r["poem_id"]] = r["poet_slug"]

    os.makedirs(args.out_dir, exist_ok=True)
    for split, name in (("train", "train"), ("val", "validation")):
        rows, dropped = [], 0
        for line in open(os.path.join(args.work_dir, f"sft_{split}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            ex = str(r.get("exemplar_id") or "")
            ex_poet = poet_of.get(int(ex[6:])) if ex.startswith("train_") else None
            if poet_of.get(r["poem_id"]) in recent or ex_poet in recent:
                dropped += 1
                continue
            r["poet_slug"] = poet_of.get(r["poem_id"])
            r.pop("split", None)
            rows.append(r)
        out = os.path.join(args.out_dir, f"{name}.parquet")
        pq.write_table(pa.Table.from_pylist(rows), out, compression="zstd")
        print(f"{name}: {len(rows):,} samples ({dropped:,} left out) -> {out}")


if __name__ == "__main__":
    main()
