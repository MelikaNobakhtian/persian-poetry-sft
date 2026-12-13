#!/usr/bin/env bash
# Score a generated-poem CSV (paper layout, see generation/to_paper_csv.py) with the
# benchmark's full metric suite. Each stage is skipped if its output already exists.
#
#   bash evaluation/run_eval.sh results/generated/qwen3-8b-sft-v1.csv work/eval/v1
#
# The scorers come from the benchmark repo (fetch with tools/get_benchmark.sh).
# Needs: the meter classifier in models/parsbert_meter9_run/ (config.json +
# parsbert_meter9.best.pth) and, for Novelty-n, the Ganjoor corpus CSV (column `verse`)
# in GANJOOR_CORPUS_CSV. Perplexity downloads Llama-3.1-8B, Qwen2.5-7B and Gemma-3-4B.
set -eu
CSV=$1; OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=${BENCHMARK_DIR:-$HERE/../external/persian-poetry-llm}/evaluation
CLASSIFIER=${CLASSIFIER_DIR:-$HERE/../models/parsbert_meter9_run}
CORPUS=${GANJOOR_CORPUS_CSV:-$HERE/../external/ganjoor_corpus.csv}
mkdir -p "$OUT"/{meter,diversity,perplexity,semantic}

echo "## meter accuracy";   [ -f "$OUT/meter/group_scores.csv" ] || \
  python "$BENCH/evaluate_meter_accuracy.py" --csv "$CSV" --run_dir "$CLASSIFIER" --out_dir "$OUT/meter" --batch_size 64
echo "## diversity/novelty"; [ -f "$OUT/diversity/group_metrics.csv" ] || \
  python "$BENCH/eval_distinct.py" --gen-csv "$CSV" --eval-dir "$OUT/diversity" --ganjoor-csv "$CORPUS" --skip-self-test
echo "## perplexity";       [ -f "$OUT/perplexity/poems_with_perplexity.csv" ] || \
  python "$BENCH/perplexity.py" --gen-csv "$CSV" --eval-dir "$OUT/perplexity"
echo "## semantic similarity"; [ -f "$OUT/semantic/four_poem_pairwise_semantic_similarity.csv" ] || \
  python "$HERE/compute_semantic_similarity.py" "$CSV" "$OUT/semantic"
echo "## done"
