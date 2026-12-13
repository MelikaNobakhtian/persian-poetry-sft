"""
Continuation of the poetry LoRA run, to convergence and (if it comes) overfitting.

Why this is a warm start and not --resume_from_checkpoint
--------------------------------------------------------
Run 1 finished its cosine schedule: global_step == max_steps == 1554 and the
LR at step 1550 was 3.15e-09. Resuming reloads scheduler.pt, so training would
proceed at LR ~= 0 and learn nothing. So we load the ADAPTER WEIGHTS from
run 1's final checkpoint and give it a fresh optimizer + fresh schedule.
The Adam moments in optimizer.pt belong to the dead schedule and are dropped
deliberately.

Same 49,684-sample training set as run 1 (the "Option 1" convergence question),
same effective batch, same lr peak. Two deliberate changes:
  * lora_dropout 0.05 -> 0.0: dropout is a regulariser, and the point of this
    run is to stop regularising and see where it lands.
  * a probe at every save: the model generates a FIXED set of benchmark prompts
    from GPU memory while it is already loaded, and the text is written to disk.
    Checkpoint weights get rotated away (save_total_limit), the probe outputs do
    not -- so every rung's behaviour survives even after its weights are gone.
    Metrics are computed offline afterwards from the saved text.

Usage:
  python train_continue.py --smoke                 # short sanity run
  python train_continue.py --epochs 4 --batch 2 --grad-accum 32
"""
import argparse, json, os, time, math
import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, TrainingArguments,
                          Trainer, DataCollatorForSeq2Seq, TrainerCallback)
from peft import LoraConfig, get_peft_model, PeftModel

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_sft import PoemSFT, DIR, MODEL_ID, MAX_LEN, VAL_SUBSET
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sft_data"))
import prompts as bp

INIT_ADAPTER = os.path.join(DIR, "qwen3-8b-poetry-lora", "checkpoint-1554")
STRATEGIES = ["zero_shot", "instruction", "one_shot", "completion", "cot"]


# ---------------------------------------------------------------- probe set --
def build_probe_specs(n_specs, seed=0):
    """A FIXED, form-stratified subset of the 128-spec benchmark grid.

    The same specs at every rung, so the trajectory is comparable rung to rung
    and to the headline 128-spec numbers. Deterministic given (n_specs, seed).
    """
    import random
    combos = bp.build_combinations(bp.POEM_FORMS)
    by_form = {}
    for c in combos:
        by_form.setdefault(c["form_key"], []).append(c)
    rng = random.Random(seed)
    per_form = max(1, n_specs // len(by_form))
    picked = []
    for fk in sorted(by_form):
        pool = sorted(by_form[fk], key=lambda c: str(c.get("poem_id")))
        rng.shuffle(pool)
        picked.extend(pool[:per_form])
    return picked[:n_specs]


class ProbeCallback(TrainerCallback):
    """Generate the probe set at every save, straight from the in-memory model.

    Runs on the GPU the trainer is already using -- no second model is loaded,
    which matters because two 8B fp16 models do not fit in 23.5 GiB.
    """

    def __init__(self, tok, specs, out_dir, max_new=512, batch_size=8):
        self.tok, self.specs, self.out_dir = tok, specs, out_dir
        self.max_new, self.batch_size = max_new, batch_size
        os.makedirs(out_dir, exist_ok=True)
        self.completion_parser = bp.make_completion_response_parser(
            bp.COMPLETION_SEED_INDEX)
        # prompts are built ONCE: identical text at every rung by construction
        self.items = []
        for strat in STRATEGIES:
            for c in specs:
                spec = dict(c)
                try:
                    sysp, userp = bp.build_prompt(strat, spec)
                except Exception:
                    continue
                text = tok.apply_chat_template(
                    [{"role": "system", "content": sysp},
                     {"role": "user", "content": userp}],
                    tokenize=False, add_generation_prompt=True,
                    enable_thinking=False)
                self.items.append({"spec": spec, "strategy": strat, "text": text})
        print(f"[probe] {len(self.items)} prompts "
              f"({len(specs)} specs x {len(STRATEGIES)} strategies)", flush=True)

    @torch.no_grad()
    def on_save(self, args, state, control, model=None, **kw):
        if model is None:
            return
        step = state.global_step
        path = os.path.join(self.out_dir, f"probe_step{step:06d}.jsonl")
        if os.path.exists(path):
            return
        t0 = time.time()
        was_training = model.training
        model.eval()
        # generation needs the kv-cache and no checkpointing; both are restored
        # afterwards or the next training step silently slows to a crawl
        model.config.use_cache = True
        try:
            model.base_model.model.gradient_checkpointing_disable()
        except Exception:
            pass

        recs = []
        for i in range(0, len(self.items), self.batch_size):
            chunk = self.items[i:i + self.batch_size]
            enc = self.tok([c["text"] for c in chunk], return_tensors="pt",
                           padding=True, padding_side="left").to(model.device)
            out = model.generate(
                **enc, max_new_tokens=self.max_new,
                do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                pad_token_id=self.tok.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            for c, g in zip(chunk, gen):
                raw = self.tok.decode(g, skip_special_tokens=True)
                poem = raw.replace("\r\n", "\n").strip()
                r = {**c["spec"], "strategy": c["strategy"], "step": step,
                     "raw_output": raw, "poem": poem, "error": None,
                     "analysis": None, "cot_json_ok": None,
                     "max_tokens": self.max_new, "temperature": 1.0}
                if c["strategy"] == "cot":
                    p = bp.parse_cot_response(raw, c["spec"])
                    r["poem"] = (p.get("poem") or "").replace("\r\n", "\n").strip()
                    r["analysis"] = p.get("analysis")
                    r["cot_json_ok"] = p.get("cot_json_ok")
                elif c["strategy"] == "completion":
                    p = self.completion_parser(raw, c["spec"])
                    r["poem"] = p["poem"].replace("\r\n", "\n").strip()
                    r["completion_seed"] = p["completion_seed"]
                    r["completion_continuation"] = p["completion_continuation"]
                    r["completion_seed_id"] = p["completion_seed_id"]
                recs.append(r)

        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # restore the training configuration
        model.config.use_cache = False
        try:
            model.base_model.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass
        if was_training:
            model.train()

        # the loss curve, saved next to the probe so a deleted checkpoint's
        # numbers survive with its outputs
        hist = os.path.join(self.out_dir, "loss_history.json")
        json.dump(state.log_history, open(hist, "w"), indent=1)
        print(f"[probe] step {step}: {len(recs)} poems in {time.time()-t0:.0f}s "
              f"-> {os.path.basename(path)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    # bs=1 x accum=64 is forced: bs=2 OOMs (16.3 GiB of fp16 weights leaves
    # ~7 GiB for activations, and bs=1 already peaks at 21.5/23.5 GiB)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init-adapter", default=INIT_ADAPTER)
    ap.add_argument("--probe-specs", type=int, default=64)
    # 1024 covers ~p99 of run-1 output lengths (measured max 1502, p95 ~615).
    # Costs almost nothing when unused since generation stops at EOS.
    ap.add_argument("--probe-max-new", type=int, default=1024)
    ap.add_argument("--save-steps", type=int, default=250)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(DIR, "qwen3-8b-poetry-lora-run2"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train = PoemSFT(os.path.join(DIR, "sft_train.jsonl"), tok, args.max_len,
                    limit=(400 if args.smoke else 0))
    val = PoemSFT(os.path.join(DIR, "sft_val.jsonl"), tok, args.max_len,
                  limit=(64 if args.smoke else 0),
                  subset=(0 if args.smoke else VAL_SUBSET))
    print(f"train {len(train):,} | val {len(val):,} | max_len {args.max_len}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.init_adapter:
        # warm start: run 1's learned weights, trainable, fresh optimizer
        print(f"warm start from {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        for n, m in model.named_modules():          # dropout off for this run
            if hasattr(m, "lora_dropout"):
                for k in list(m.lora_dropout.keys()):
                    m.lora_dropout[k] = torch.nn.Identity()
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=32, lora_dropout=0.0, use_rslora=True,
            bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    eff = args.batch * args.grad_accum
    if args.smoke:
        total_steps, warmup = 12, 2
    else:
        total_steps = math.ceil(len(train) * args.epochs / eff)
        warmup = max(1, int(0.03 * total_steps))    # short: weights are warm
    print(f"effective batch {eff} | total steps {total_steps} | warmup {warmup}")

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=(1 if args.smoke else args.epochs),
        max_steps=(12 if args.smoke else -1),
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        logging_steps=(1 if args.smoke else 25),
        eval_strategy="steps",
        eval_steps=(6 if args.smoke else args.save_steps),
        save_strategy="steps",
        save_steps=(6 if args.smoke else args.save_steps),
        save_total_limit=args.save_total_limit,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # no group_by_length: removed in transformers v5, and pointless anyway
        # since bs=2 OOMs on this card -- at bs=1 there is no padding to group
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    specs = build_probe_specs(8 if args.smoke else args.probe_specs)
    probe = ProbeCallback(tok, specs, os.path.join(args.out, "probes"),
                          max_new=args.probe_max_new,
                          batch_size=(4 if args.smoke else 8))

    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=targs, train_dataset=train,
                      eval_dataset=val, data_collator=collator,
                      callbacks=[probe])

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    dt = time.time() - t0

    peak = torch.cuda.max_memory_allocated() / 1024**3
    _, total = torch.cuda.mem_get_info()
    steps = trainer.state.global_step
    print("\n" + "=" * 60)
    print(f"steps {steps} | wall {dt/3600:.2f} h | {dt/max(steps,1):.1f}s/step")
    print(f"peak VRAM {peak:.1f} / {total/1024**3:.1f} GiB | truncated {train.n_trunc}")
    trainer.save_model(args.out)
    json.dump(trainer.state.log_history,
              open(os.path.join(args.out, "probes", "loss_history.json"), "w"), indent=1)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
