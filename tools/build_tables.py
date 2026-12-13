"""
Build the summary tables shown in the README from the group-level results.

Every number is a mean over (strategy x form) groups. Meter accuracy is undefined for free
verse, so it averages the seven metered forms; the other measures average all eight.

    python tools/build_tables.py                    # results/summary_*.csv + markdown
    python tools/build_tables.py --with-benchmark   # also print the reference comparison with
                                                    # the models evaluated in the benchmark paper
                                                    # (read from BENCHMARK_DIR, not stored here)
"""
import argparse, glob, os, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
ORDER = ["qwen3-8b-base", "qwen3-8b-sft-v1", "qwen3-8b-sft-v2"]
STRATS = ["zero_shot", "instruction", "one_shot", "completion", "cot"]


def tables(res, order):
    meter = pd.read_csv(res / "meter/group_scores.csv")
    div = pd.read_csv(res / "diversity/group_metrics.csv")
    ppl = pd.read_csv(res / "perplexity/group_perplexity.csv")
    by_strat = (100 * meter.groupby(["model", "strategy"])["mean_accuracy"].mean()
                .unstack()[STRATS]).reindex(order)
    by_strat["mean (5)"] = by_strat[STRATS].mean(axis=1)
    by_strat["exemplar gap"] = (by_strat[["one_shot", "completion"]].mean(axis=1)
                                - by_strat[["zero_shot", "instruction"]].mean(axis=1))
    summary = pd.DataFrame({
        "meter_accuracy": 100 * meter.groupby("model")["mean_accuracy"].mean(),
        "distinct_2": 100 * div.groupby("model")["distinct_2"].mean(),
        "novelty_2": 100 * div.groupby("model")["novelty_2"].mean(),
        "self_bleu": 100 * div.groupby("model")["self_bleu"].mean(),
        "ppl_beyt_llama": ppl.groupby("model")["beit_ppl_meta_llama_3_1_8b_mean"].mean(),
    }).reindex(order)
    return by_strat.round(1), summary.round(1)


def latin_share(csvs):
    """% of poems (continuation only for Completion) containing a Latin-script word."""
    out = {}
    for f in csvs:
        d = pd.read_csv(f)
        txt = [c if s == "completion" else p for s, c, p in zip(d.strategy, d.completion_continuation, d.poem)]
        latin = pd.Series(txt).astype(str).str.contains(r"[A-Za-z]{2,}")
        for m, g in latin.groupby(d.model.values):
            out[m] = round(100 * g.mean(), 1)
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-benchmark", action="store_true")
    args = ap.parse_args()

    by_strat, summary = tables(RES, ORDER)
    summary["poems_with_latin_tokens_pct"] = latin_share(sorted(glob.glob(str(RES / "generated/*.csv"))))
    mem = pd.read_csv(RES / "memorization.csv").set_index("model")["copied_from_ganjoor"]
    summary["verbatim_ganjoor_hemistichs"] = mem
    by_strat.to_csv(RES / "summary_meter_by_strategy.csv")
    summary.to_csv(RES / "summary_by_model.csv")
    print(by_strat.to_markdown(), "\n")
    print(summary.to_markdown())

    if args.with_benchmark:
        from config import BENCHMARK_DIR
        bres = Path(BENCHMARK_DIR) / "results"
        if not (bres / "meter/group_scores.csv").exists():
            sys.exit(f"benchmark results not found under {bres} (run tools/get_benchmark.sh)")
        api = ["gemini-3.5-flash", "gpt-5.4", "deepseek-v4-flash", "gemma-4-26b-a4b-it"]
        b_strat, b_sum = tables(bres, api)
        print("\nReference: models evaluated in the benchmark paper (from", bres, ")\n")
        print(b_strat.to_markdown(), "\n")
        print(b_sum.to_markdown())


if __name__ == "__main__":
    main()
