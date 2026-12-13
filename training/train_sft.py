"""
LoRA SFT of Qwen3-8B on the Persian poetry samples.

Recipe follows the Arabic paper's finetune/config.yaml where it transfers:
  lr 1e-4, cosine, warmup_ratio 0.1, effective batch 64, LoRA r=64 alpha=32
  dropout 0.05, rslora, gradient checkpointing, eval every N steps (monitoring
  only -- no load_best_model_at_end, matching their config).

Single-GPU deltas, forced by a 24GB Turing card:
  * fp16 not bf16 (sm_75 has no bf16 tensor cores)
  * batch 1 x grad_accum 64 to reproduce their effective batch of 64
    (they used 8 x 2 x 4 GPUs)
  * attn_implementation="sdpa" (flash-attn-2 needs sm_80+)
  * completion-only loss: mask through the assistant header + the empty
    <think></think> block that enable_thinking=False injects.

Usage:
  python train_sft.py --smoke        # ~30 steps, prints throughput + peak VRAM
  python train_sft.py                # full run
"""
import argparse, json, os, time, math
import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, TrainingArguments,
                          Trainer, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
from config import GANJOOR_DIR, WORK_DIR, REGISTRY_DIR, REPO, BASE_MODEL  # noqa: E402

DIR = str(WORK_DIR)
MODEL_ID = BASE_MODEL
MAX_LEN = 2048          # 0.00% of samples exceed this (measured); 1024 would cut 20.6%
VAL_SUBSET = 1500       # in-training monitoring only; full val kept for final analysis


class PoemSFT(Dataset):
    """Tokenized (prompt, target) pairs with completion-only loss masking."""

    def __init__(self, path, tok, max_len, limit=0, subset=0, seed=0):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if subset and subset < len(rows):
            import random
            random.Random(seed).shuffle(rows)
            rows = rows[:subset]
        if limit:
            rows = rows[:limit]
        self.rows, self.tok, self.max_len = rows, tok, max_len
        self.n_trunc = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        m = self.rows[i]["messages"]
        # prompt = everything up to and including the assistant header +
        # the empty <think></think> block the template injects. The model never
        # needs to learn to emit that; the template re-inserts it at inference.
        prompt = self.tok.apply_chat_template(
            m[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = self.tok.apply_chat_template(
            m, tokenize=False, enable_thinking=False)
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = self.tok(full, add_special_tokens=False)["input_ids"]
        if len(f_ids) > self.max_len:
            f_ids = f_ids[: self.max_len]
            self.n_trunc += 1
        labels = list(f_ids)
        for j in range(min(len(p_ids), len(labels))):
            labels[j] = -100                      # mask the prompt
        return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--grad-accum", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(DIR, "qwen3-8b-poetry-lora"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train = PoemSFT(os.path.join(DIR, "sft_train.jsonl"), tok, args.max_len,
                    limit=(400 if args.smoke else 0))
    val = PoemSFT(os.path.join(DIR, "sft_val.jsonl"), tok, args.max_len,
                  limit=(64 if args.smoke else 0),
                  subset=(0 if args.smoke else VAL_SUBSET))
    print(f"train samples: {len(train):,} | val samples: {len(val):,} | max_len {args.max_len}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=32, lora_dropout=0.05, use_rslora=True,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    # transformers v5 dropped warmup_ratio; compute the equivalent step count
    # (the Arabic paper's config uses warmup_ratio 0.1)
    if args.smoke:
        total_steps, warmup = 30, 3
    else:
        total_steps = math.ceil(len(train) * args.epochs / args.grad_accum)
        warmup = max(1, int(0.1 * total_steps))
    print(f"total optimizer steps: {total_steps} | warmup: {warmup}")

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=(1 if args.smoke else args.epochs),
        max_steps=(30 if args.smoke else -1),
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        logging_steps=(1 if args.smoke else 50),
        eval_strategy=("no" if args.smoke else "steps"),
        eval_steps=200,
        save_strategy=("no" if args.smoke else "steps"),
        save_steps=100,
        save_total_limit=3,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=targs, train_dataset=train,
                      eval_dataset=(None if args.smoke else val), data_collator=collator)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    dt = time.time() - t0

    peak = torch.cuda.max_memory_allocated() / 1024**3
    _, total = torch.cuda.mem_get_info()
    n_tok = sum(len(train[i]["input_ids"]) for i in range(min(len(train), 200)))
    avg_tok = n_tok / min(len(train), 200)
    steps = 30 if args.smoke else trainer.state.global_step
    samples_done = steps * args.grad_accum
    print("\n" + "=" * 60)
    print(f"steps {steps} | wall {dt/60:.1f} min | {dt/steps:.1f}s/optimizer-step")
    print(f"samples processed   : {samples_done:,}")
    print(f"avg tokens/sample   : {avg_tok:.0f}")
    print(f"throughput          : {samples_done*avg_tok/dt:,.0f} tok/s "
          f"({samples_done*avg_tok/dt*3600/1e6:.2f}M tok/h)")
    print(f"peak VRAM allocated : {peak:.1f} GiB / {total/1024**3:.1f} GiB")
    print(f"truncated samples   : {train.n_trunc}")
    if args.smoke:
        ep_tok = 763 * 49684
        rate = samples_done * avg_tok / dt * 3600
        for ep in (2, 3):
            print(f"  projected {ep} epochs: {ep*ep_tok/1e6:.0f}M tokens -> "
                  f"{ep*ep_tok/rate:.0f} h")
    else:
        trainer.save_model(args.out)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
