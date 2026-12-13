"""
Convert a run_generate.py output directory into ONE CSV using the exact column
layout of Poetry/poem_output/all_poems_combined.csv, so these rows can be
concatenated with the four API models and fed to the existing evaluation
scripts unchanged (evaluate_meter_accuracy.py, eval_distinct.py, perplexity.py).

Usage:
  python to_paper_csv.py --in-dir base_output --tag base \
      --model qwen3-8b-base --model-id Qwen/Qwen3-8B --out base_poems.csv
"""
import argparse, json, glob, os, datetime
import pandas as pd

# column order copied from all_poems_combined.csv
COLUMNS = [
    "form_key", "form_name", "theme", "meter", "length_type", "length_low",
    "length_high", "poem_id", "global_idx", "completion_seed_id", "model",
    "model_id", "strategy", "temperature", "max_tokens", "system_prompt",
    "prompt", "poem", "completion_seed", "completion_continuation", "error",
    "timestamp", "analysis", "cot_json_ok", "example_id", "example_source",
]

ap = argparse.ArgumentParser()
ap.add_argument("--in-dir", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--model-id", default="Qwen/Qwen3-8B")
ap.add_argument("--out", required=True)
args = ap.parse_args()

rows = []
for path in sorted(glob.glob(os.path.join(args.in_dir, f"{args.tag}_*.jsonl"))):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        strat = r.get("strategy")
        poem = r.get("poem") or ""
        rows.append({
            "form_key": r.get("form_key"),
            "form_name": r.get("form_name"),
            "theme": r.get("theme"),
            "meter": r.get("meter"),
            "length_type": r.get("length_type"),
            "length_low": r.get("length_low"),
            "length_high": r.get("length_high"),
            "poem_id": r.get("poem_id"),
            "global_idx": r.get("global_idx"),
            "completion_seed_id": r.get("completion_seed_id"),
            "model": args.model,
            "model_id": args.model_id,
            "strategy": strat,
            "temperature": r.get("temperature", 1.0),
            "max_tokens": r.get("max_tokens"),
            "system_prompt": r.get("system_prompt"),
            "prompt": r.get("user_prompt"),
            "poem": poem,
            "completion_seed": r.get("completion_seed"),
            # set by the notebook's own completion parser in run_generate.py:
            # poem = seed + continuation, continuation kept separate for scoring
            "completion_continuation": r.get("completion_continuation"),
            "error": r.get("error"),
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "analysis": r.get("analysis"),
            "cot_json_ok": r.get("cot_json_ok"),
            "example_id": r.get("example_id"),
            "example_source": r.get("example_source"),
        })

df = pd.DataFrame(rows).reindex(columns=COLUMNS)
df.to_csv(args.out, index=False)
print(f"wrote {len(df)} rows -> {args.out}")
print(df.groupby(["strategy", "form_key"]).size().unstack(fill_value=0).to_string())
n_err = df["error"].notna().sum()
n_empty = (df["poem"].fillna("").str.strip() == "").sum()
print(f"errors: {n_err} | empty poems: {n_empty}")
