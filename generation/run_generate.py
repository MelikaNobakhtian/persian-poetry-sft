"""
Run a model through the benchmark's 128-poem grid for each strategy, using the
notebook's own prompt builders (via benchmark_prompts).

Same protocol as run_baseline.py -- this is that script generalized to take an
optional LoRA adapter, so the fine-tuned run is byte-identical to the baseline
apart from the adapter itself:
  * temperature=1.0 per the paper. Qwen3's generation_config.json ships
    0.6/top_k=20/top_p=0.95, which would silently override it -- set explicitly.
  * enable_thinking=False: matches training, and stops <think> blocks from
    corrupting poem parsing.
  * fp16, not bf16: Turing (sm_75) has no bf16 tensor cores.
  * sdpa: flash-attn-2 needs sm_80+.

Usage:
  python run_generate.py --adapter qwen3-8b-poetry-lora --tag sft \
                         --out-dir sft_output [--strategies ...] [--limit N]
"""
import argparse, json, os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sft_data"))
import prompts as bp
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, REGISTRY_DIR, REPO, BASE_MODEL  # noqa: E402


MODEL_ID = BASE_MODEL
# the paper's full grid: 5 strategies x 128 specs = 640 generations per model
STRATEGIES = ["zero_shot", "instruction", "one_shot", "completion", "cot"]

# token caps come from the notebook's own GenerationConfig, so they match the
# API runs exactly: 4096 for the four generation strategies, 8192 for CoT
# (which emits an analysis block before the poem).
MAX_NEW = {s: bp.GEN_CONFIG.max_tokens for s in STRATEGIES}
MAX_NEW["cot"] = bp.COT_GEN_CONFIG.max_tokens


def gpu_mem():
    free, total = torch.cuda.mem_get_info()
    return f"{(total-free)/1024**3:.1f}/{total/1024**3:.1f} GiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="path to a PEFT LoRA adapter")
    ap.add_argument("--tag", default="base", help="filename prefix, e.g. 'sft'")
    ap.add_argument("--out-dir", default=str(WORK_DIR / "generations"))
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--limit", type=int, default=0, help="cap specs per strategy (smoke test)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"loading {MODEL_ID} (fp16)...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map="cuda:0",
        attn_implementation="sdpa",
    )
    if args.adapter:
        from peft import PeftModel
        print(f"applying LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter, torch_dtype=torch.float16)
        # merge so generation runs at base-model speed (no per-layer LoRA hooks)
        model = model.merge_and_unload()
        print("adapter merged into base weights")
    model.eval()
    print(f"loaded in {time.time()-t0:.0f}s | gpu {gpu_mem()}")

    completion_parser = bp.make_completion_response_parser(bp.COMPLETION_SEED_INDEX)
    combos = bp.build_combinations(bp.POEM_FORMS)
    if args.limit:
        combos = combos[: args.limit]

    for strat in strategies:
        out_path = os.path.join(args.out_dir, f"{args.tag}_{strat}.jsonl")
        print(f"\n=== {strat} ({len(combos)} specs) -> {out_path}")
        records, prompts, specs = [], [], []

        for c in combos:
            spec = dict(c)
            try:
                sysp, userp = bp.build_prompt(strat, spec)
            except Exception as e:
                records.append({**spec, "strategy": strat, "error": f"{type(e).__name__}: {e}"})
                continue
            text = tok.apply_chat_template(
                [{"role": "system", "content": sysp},
                 {"role": "user", "content": userp}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            # build_completion_prompt annotates spec["completion_seed_id"] via
            # lookup_completion_seed(); the raw COMPLETION_SEED_INDEX key
            # (form, meter, theme) misses the registry's fallbacks, so never
            # index it directly here.
            prompts.append(text)
            specs.append({**spec, "system_prompt": sysp, "user_prompt": userp})

        t0 = time.time()
        for i in range(0, len(prompts), args.batch_size):
            batch_p = prompts[i:i + args.batch_size]
            batch_s = specs[i:i + args.batch_size]
            enc = tok(batch_p, return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW[strat],
                    do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                    pad_token_id=tok.pad_token_id,
                )
            gen = out[:, enc["input_ids"].shape[1]:]
            for s, g in zip(batch_s, gen):
                raw = tok.decode(g, skip_special_tokens=True)
                poem = raw.replace("\r\n", "\n").strip()
                rec = {**s, "strategy": strat, "raw_output": raw,
                       "poem": poem, "error": None,
                       "analysis": None, "cot_json_ok": None,
                       "max_tokens": MAX_NEW[strat], "temperature": 1.0}
                if strat == "cot":
                    # CoT returns {"analysis": ..., "poem": ...}; the notebook's
                    # own four-stage fallback parser handles malformed JSON.
                    p = bp.parse_cot_response(raw, s)
                    rec["poem"] = (p.get("poem") or "").replace("\r\n", "\n").strip()
                    rec["analysis"] = p.get("analysis")
                    rec["cot_json_ok"] = p.get("cot_json_ok")
                elif strat == "completion":
                    # the notebook's own parser: strips an echoed seed, then
                    # sets poem = seed + continuation (what the API runs store)
                    # and keeps the continuation separately for scoring.
                    p = completion_parser(raw, s)
                    rec["poem"] = p["poem"].replace("\r\n", "\n").strip()
                    rec["completion_seed"] = p["completion_seed"]
                    rec["completion_continuation"] = p["completion_continuation"]
                    rec["completion_seed_id"] = p["completion_seed_id"]
                records.append(rec)
            done = min(i + args.batch_size, len(prompts))
            el = time.time() - t0
            print(f"  {done}/{len(prompts)}  {el:.0f}s  "
                  f"({el/max(done,1):.1f}s/poem)  gpu {gpu_mem()}", flush=True)

        with open(out_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = sum(1 for r in records if not r.get("error"))
        print(f"  wrote {len(records)} records ({ok} ok, {len(records)-ok} errors)")


if __name__ == "__main__":
    main()
