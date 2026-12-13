"""
Publish the model, datasets and (optionally) the meter classifier to the Hugging Face Hub.

Repos are created PRIVATE; make them public on the Hub when you are ready.
Needs a write token for YOUR account:  export HF_TOKEN=hf_...

    python hf/upload.py --user <hf-username> --dry-run          # list what would be uploaded
    python hf/upload.py --user <hf-username> model datasets      # upload
    python hf/upload.py --user <hf-username> classifier          # optional

Paths default to the layout produced by the README steps; override them with flags.
"""
import argparse, os, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja"]


def card(name, user):
    return (HERE / name).read_text(encoding="utf-8").replace("{HF_USER}", user)


def plan(args):
    u = args.user
    jobs = []
    if "model" in args.what:
        repo = f"{u}/Qwen3-8B-Persian-Poetry-LoRA"
        for rev, src in (("main", args.v1), ("v2-6epochs", args.v2)):
            files = [(Path(src) / f, f) for f in ADAPTER_FILES]
            files.append((card("model_card.md", u), "README.md"))
            jobs.append(("model", repo, rev, files))
    if "datasets" in args.what:
        jobs.append(("dataset", f"{u}/ganjoor-enriched", "main",
                     [(Path(args.staging) / "ganjoor-enriched/data/poems.parquet", "data/poems.parquet"),
                      (card("dataset_card_ganjoor_enriched.md", u), "README.md")]))
        jobs.append(("dataset", f"{u}/persian-poetry-sft", "main",
                     [(Path(args.staging) / "persian-poetry-sft/data/train.parquet", "data/train.parquet"),
                      (Path(args.staging) / "persian-poetry-sft/data/validation.parquet", "data/validation.parquet"),
                      (card("dataset_card_sft.md", u), "README.md")]))
    if "classifier" in args.what:
        c = Path(args.classifier)
        jobs.append(("model", f"{u}/parsbert-persian-meter", "main",
                     [(c / "config.json", "config.json"),
                      (c / "parsbert_meter9.best.pth", "parsbert_meter9.best.pth"),
                      (c / "test_metrics.json", "test_metrics.json"),
                      (card("classifier_card.md", u), "README.md")]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["model", "datasets"],
                    help="any of: model datasets classifier (default: model datasets)")
    ap.add_argument("--user", required=True, help="your Hugging Face username or org")
    ap.add_argument("--v1", default="work/qwen3-8b-poetry-lora")
    ap.add_argument("--v2", default="work/qwen3-8b-poetry-lora-run2")
    ap.add_argument("--staging", default="work/hf")
    ap.add_argument("--classifier", default="models/parsbert_meter9_run")
    ap.add_argument("--public", action="store_true", help="create repos public (default: private)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = plan(args)
    missing = [str(p) for _, _, _, files in jobs for p, _ in files if isinstance(p, Path) and not p.exists()]
    for kind, repo, rev, files in jobs:
        print(f"[{kind}] {repo} @ {rev}")
        for src, dst in files:
            size = f"{src.stat().st_size / 2**20:8.1f} MB" if isinstance(src, Path) and src.exists() else "    (card)"
            print(f"    {size}  {dst}")
    if missing:
        sys.exit("missing files:\n  " + "\n  ".join(missing))
    if args.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    me = api.whoami()["name"]
    print(f"authenticated as {me}")
    for kind, repo, rev, files in jobs:
        api.create_repo(repo, repo_type=kind, private=not args.public, exist_ok=True)
        if rev != "main":
            api.create_branch(repo, repo_type=kind, branch=rev, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            for src, dst in files:
                if isinstance(src, str):                     # a rendered card
                    p = Path(tmp) / dst
                    p.write_text(src, encoding="utf-8")
                    src = p
                api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=repo,
                                repo_type=kind, revision=rev, commit_message=f"Upload {dst}")
        print(f"  done: https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}")


if __name__ == "__main__":
    main()
