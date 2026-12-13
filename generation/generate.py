"""
Write a Persian poem with the fine-tuned model.

    python generation/generate.py --form ghazal --meter "فعلاتن فعلاتن فعلاتن فعلن" \
        --theme "عشق و دلتنگی" --beyts 5-7

Forms: ghazal, qasideh, masnavi, qeteh, rubai, dobayti, takbeyt (and sher_no, free verse).
Any meter written as feet works, e.g. "مفاعیلن مفاعیلن فعولن"; the prompt is built with
the same templates the model was trained on.

Sampling. `--persian-only` (default on) blocks every vocabulary token that contains Latin
letters: under plain temperature-1.0 sampling 14% (v1) to 29% (v2) of poems pick up stray
English/code tokens, which this removes. Defaults otherwise follow Qwen3's non-thinking
recommendation (T=0.7, top-p 0.8, top-k 20). `--paper-sampling` reproduces the benchmark
protocol instead (T=1.0, no top-p/top-k, no token blocking).
"""
import argparse, os, re, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sft_data"))
import prompts  # noqa: E402

BASE = "Qwen/Qwen3-8B"
ADAPTER = "melino2000/Qwen3-8B-Persian-Poetry-LoRA"


class BlockTokens(LogitsProcessor):
    def __init__(self, ids):
        self.ids = torch.tensor(sorted(ids))

    def __call__(self, input_ids, scores):
        scores[:, self.ids.to(scores.device)] = float("-inf")
        return scores


def latin_token_ids(tok):
    """Regular-vocabulary tokens containing a Latin letter (special tokens are kept)."""
    special = set(tok.all_special_ids)
    latin = re.compile(r"[A-Za-z]")
    return [i for i in range(tok.vocab_size)
            if i not in special and latin.search(tok.decode([i]))]


def build_spec(form, meter, theme, beyts):
    cfg = prompts.POEM_FORMS[form]
    if cfg.get("fixed_lines"):
        lo = hi = cfg["fixed_lines"]
        length_type = "fixed"
    else:
        lo, hi = (int(x) for x in (beyts or "%d-%d" % cfg["lengths"][0]).split("-"))
        length_type = "range"
    if meter:
        prompts.ensure_meter_info(meter)        # lets Instruction describe any meter
    return {"form_key": form, "form_name": cfg["name_fa"], "theme": theme, "meter": meter,
            "length_type": length_type, "length_low": lo, "length_high": hi,
            "poem_id": "custom_0001", "global_idx": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--form", required=True, choices=list(prompts.POEM_FORMS))
    ap.add_argument("--meter", default=None, help="feet, e.g. 'مفعول مفاعیل مفاعیل فعل' (not for sher_no)")
    ap.add_argument("--theme", required=True)
    ap.add_argument("--beyts", default=None, help="couplet range, e.g. 5-7 (forms without a fixed length)")
    ap.add_argument("--strategy", default="zero_shot", choices=["zero_shot", "instruction"],
                    help="instruction adds a per-foot long/short syllable table to the prompt")
    ap.add_argument("--adapter", default=ADAPTER, help="HF repo id or local adapter folder")
    ap.add_argument("--revision", default=None, help="adapter revision, e.g. v2-6epochs")
    ap.add_argument("--n", type=int, default=1, help="number of poems")
    ap.add_argument("--paper-sampling", action="store_true")
    ap.add_argument("--no-persian-only", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.form != "sher_no" and not args.meter:
        ap.error("--meter is required for metrical forms")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    spec = build_spec(args.form, args.meter, args.theme, args.beyts)
    system, user = prompts.build_prompt(args.strategy, spec)

    tok = AutoTokenizer.from_pretrained(BASE)
    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype, device_map="auto" if cuda else None)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter, revision=args.revision).merge_and_unload().eval()

    text = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok([text] * args.n, return_tensors="pt").to(model.device)

    if args.paper_sampling:
        gen = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    else:
        gen = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    processors = LogitsProcessorList()
    if not (args.paper_sampling or args.no_persian_only):
        processors.append(BlockTokens(latin_token_ids(tok)))

    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, logits_processor=processors,
                             pad_token_id=tok.eos_token_id, **gen)
    for i, seq in enumerate(out):
        poem = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if args.n > 1:
            print(f"--- {i + 1}")
        print(poem)


if __name__ == "__main__":
    main()
