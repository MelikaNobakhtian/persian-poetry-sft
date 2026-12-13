"""
Verbatim-copy check: how many generated hemistichs appear word-for-word in Ganjoor?

A hemistich counts as copied if, after normalisation (diacritics and punctuation
removed, ZWNJ -> space, whitespace collapsed), it is identical to a hemistich in
the corpus. Hemistichs shorter than 4 words are skipped: short formulaic lines
repeat across poets and say nothing about memorisation. For Completion only the
model's continuation is checked (the seed couplet is human-written).

This is a strict test: it catches exact regurgitation, not paraphrase.

    python evaluation/memorization_check.py \
        --corpus work/poems_unified_stage1.jsonl --train work/poems_train.jsonl \
        results/generated/*.csv --out results/memorization.csv
"""
import argparse, json, re
import pandas as pd

DIAC = re.compile(r"[ً-ٰٟـ]")


def norm(s):
    s = DIAC.sub("", str(s)).replace("‌", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hemistich_set(path, min_words):
    out = set()
    for line in open(path, encoding="utf-8"):
        for couplet in json.loads(line)["couplets_text"]:
            for h in couplet:
                h = norm(h)
                if len(h.split()) >= min_words:
                    out.add(h)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", help="generated-poem CSVs (paper layout)")
    ap.add_argument("--corpus", required=True, help="poems_unified_stage1.jsonl (all enriched Ganjoor verse)")
    ap.add_argument("--train", required=True, help="poems_train.jsonl (the SFT training pool)")
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--out", default="results/memorization.csv")
    args = ap.parse_args()

    corpus = hemistich_set(args.corpus, args.min_words)
    train = hemistich_set(args.train, args.min_words)
    print(f"reference hemistichs: corpus {len(corpus):,} | training pool {len(train):,}")

    rows = []
    for path in args.csvs:
        df = pd.read_csv(path)
        df = df[df.form_key != "sher_no"]          # free verse has no hemistich structure
        for model, g in df.groupby("model"):
            n = in_corpus = in_train = poems_with_copy = 0
            for _, r in g.iterrows():
                text = r.completion_continuation if r.strategy == "completion" else r.poem
                hs = [norm(x) for x in str(text).split("\n")]
                hs = [h for h in hs if len(h.split()) >= args.min_words]
                hits = [h in corpus for h in hs]
                n += len(hs)
                in_corpus += sum(hits)
                in_train += sum(h in train for h in hs)
                poems_with_copy += any(hits)
            rows.append({"model": model, "poems": len(g), "hemistichs": n,
                         "copied_from_ganjoor": in_corpus,
                         "copied_pct": round(100 * in_corpus / max(n, 1), 2),
                         "copied_from_training_pool": in_train,
                         "poems_with_any_copy": poems_with_copy})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
