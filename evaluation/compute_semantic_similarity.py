"""
Semantic similarity for the base-vs-SFT comparison (Qwen3-8b), mirroring the
exact logic already validated on the main corpus:

  1) BEYT-TO-BEYT (within poem): for each poem (sher_no excluded -- free
     verse has no beyt structure), split into 2-line beyt units, drop the
     first beyt for completion strategy (unconditional beyts[1:] -- verified
     correct/conservative for both 2-line-seed forms and takbeyt, whose
     1-line seed + 1-line continuation collapses to a single ambiguous beyt
     that this drops entirely, correctly yielding NaN for takbeyt completion).
     Mean of all pairwise cosine similarities between a poem's own beyts.

  2) PAIRWISE (cross-generation): group by (model, strategy, form_key, theme)
     into groups of 4 same-prompt generations. For completion, drop the
     seed from each poem's text -- form-aware: 1 line for sher_no/takbeyt
     (1-line seed), 2 lines otherwise (1 full beyt seed). This is the fixed
     version (the original main-corpus bug used an unconditional 2-line
     drop, which emptied out takbeyt completions entirely). Mean of the 6
     pairwise cosine similarities among the 4 poems in a group.

Model: google/embeddinggemma-300m (same as main corpus, for consistency).
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from huggingface_hub import login

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "all_poems_combined.csv"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "eval_results/semantic"
os.makedirs(OUT_DIR, exist_ok=True)

hf_token = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
login(token=hf_token, add_to_git_credential=False)

df = pd.read_csv(CSV_PATH)
valid_mask = df["poem"].notna() & df["poem"].astype(str).str.strip().ne("")
if "error" in df.columns:
    valid_mask &= df["error"].fillna("").astype(str).str.strip().eq("")
df = df.loc[valid_mask].copy()
df["poem"] = df["poem"].astype(str).str.strip()
df = df.reset_index(drop=True)

device = "cpu"
print("device:", device)
model = SentenceTransformer("google/embeddinggemma-300m", device=device, token=hf_token)

ONE_LINE_SEED_FORMS = {"sher_no", "takbeyt"}


# =========================================================== 1) beyt-level ===
def split_poem_into_beyts(poem_text):
    if not isinstance(poem_text, str):
        return []
    normalized_text = poem_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized_text:
        return []
    nonempty_lines = [line.strip() for line in normalized_text.split("\n") if line.strip()]
    return [f"{nonempty_lines[i]}\n{nonempty_lines[i + 1]}" for i in range(0, len(nonempty_lines) - 1, 2)]


beyt_out = os.path.join(OUT_DIR, "all_poems_with_mean_beyt_similarity.csv")
if os.path.exists(beyt_out):
    print(f"SKIP beyt-level stage -- already done, found {beyt_out}")
else:
    result_df = df.copy()
    result_df["mean_beyt_semantic_similarity"] = np.nan

    free_verse_mask = result_df["form_key"].fillna("").astype(str).str.strip().eq("sher_no")
    eligible_mask = ~free_verse_mask
    eligible_indices = result_df.index[eligible_mask].tolist()

    all_beyts, poem_beyt_ranges = [], {}
    for row_index in eligible_indices:
        beyts = split_poem_into_beyts(result_df.at[row_index, "poem"])
        if str(result_df.at[row_index, "strategy"]).strip().lower() == "completion":
            beyts = beyts[1:]
        start = len(all_beyts)
        all_beyts.extend(beyts)
        poem_beyt_ranges[row_index] = (start, len(all_beyts))

    print(f"beyt-level: {len(eligible_indices)} eligible poems, {len(all_beyts)} beyts total")
    beyt_embeddings = model.encode(all_beyts, batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=True, convert_to_numpy=True) if all_beyts else np.zeros((0, 768))

    for row_index, (start, end) in poem_beyt_ranges.items():
        n = end - start
        if n < 2:
            continue
        embs = beyt_embeddings[start:end]
        sim_matrix = embs @ embs.T
        upper = np.triu_indices(n, k=1)
        result_df.at[row_index, "mean_beyt_semantic_similarity"] = float(sim_matrix[upper].mean())

    result_df["mean_beyt_semantic_similarity"] = result_df["mean_beyt_semantic_similarity"].round(6)
    result_df.to_csv(beyt_out, index=False, encoding="utf-8-sig")
    n_calc = result_df["mean_beyt_semantic_similarity"].notna().sum()
    print(f"saved -> {beyt_out} | poems with a computed value: {n_calc}/{len(result_df)}")


# ============================================================ 2) pairwise ===
GROUP_COLUMNS = ["model", "model_id", "strategy", "form_key", "form_name", "theme"]
df["_source_order"] = np.arange(len(df))
sort_columns = GROUP_COLUMNS + ["global_idx", "_source_order"]
df_sorted = df.sort_values(sort_columns, kind="stable").reset_index(drop=True)
df_sorted["embedding_index"] = np.arange(len(df_sorted))

group_sizes = df_sorted.groupby(GROUP_COLUMNS, dropna=False).size()
invalid_groups = group_sizes[group_sizes.ne(4)]
if not invalid_groups.empty:
    print("WARNING: groups without exactly 4 poems:")
    print(invalid_groups)

side_columns = ["embedding_index", "poem_id", "global_idx", "meter", "length_low", "length_high", "poem"]
records = []
for group_values, group in df_sorted.groupby(GROUP_COLUMNS, dropna=False, sort=False):
    group = group.sort_values(["global_idx", "_source_order"], kind="stable")
    record = dict(zip(GROUP_COLUMNS, group_values))
    for poem_number, (_, poem_row) in enumerate(group.iterrows(), start=1):
        for column in side_columns:
            record[f"{column}_{poem_number}"] = poem_row[column]
    records.append(record)
four_poems_df = pd.DataFrame(records)
print("pairwise groups:", len(four_poems_df))

poems_for_similarity = df_sorted["poem"].tolist()
completion_mask = df_sorted["strategy"].fillna("").astype(str).str.strip().str.lower().eq("completion")
for row_index in df_sorted.index[completion_mask]:
    poem_lines = [line.strip() for line in
                  poems_for_similarity[row_index].replace("\r\n", "\n").replace("\r", "\n").split("\n")
                  if line.strip()]
    form_key = df_sorted.loc[row_index, "form_key"]
    n_drop = 1 if form_key in ONE_LINE_SEED_FORMS else 2
    poems_for_similarity[row_index] = "\n".join(poem_lines[n_drop:])

n_empty = sum(1 for i in df_sorted.index[completion_mask] if not poems_for_similarity[i].strip())
print(f"completion rows now empty after seed-drop: {n_empty} (should be 0)")

embeddings = model.encode(poems_for_similarity, batch_size=16, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True)

pair_positions = list(combinations(range(1, 5), 2))
similarity_columns = []
for a, b in pair_positions:
    idx_a = four_poems_df[f"embedding_index_{a}"].to_numpy(dtype=int)
    idx_b = four_poems_df[f"embedding_index_{b}"].to_numpy(dtype=int)
    col = f"similarity_{a}_{b}"
    similarity_columns.append(col)
    four_poems_df[col] = np.einsum("ij,ij->i", embeddings[idx_a], embeddings[idx_b])

four_poems_df["mean_semantic_similarity"] = four_poems_df[similarity_columns].mean(axis=1)
four_poems_df[similarity_columns + ["mean_semantic_similarity"]] = four_poems_df[
    similarity_columns + ["mean_semantic_similarity"]].round(6)
four_poems_df = four_poems_df.drop(columns=[f"embedding_index_{i}" for i in range(1, 5)])

pair_out = os.path.join(OUT_DIR, "four_poem_pairwise_semantic_similarity.csv")
four_poems_df.to_csv(pair_out, index=False, encoding="utf-8-sig")
print(f"saved -> {pair_out} | groups: {len(four_poems_df)} | mean: {four_poems_df['mean_semantic_similarity'].mean():.4f}")
