"""
Draw the README figures from results/.

    python tools/make_figures.py      # writes figures/*.png
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# reference palette (light mode): categorical slots 1-2, text inks, recessive grid
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
})

BASE_GRAY = "#a3a3a3"     # the untuned model is context, not a series to compare hues against
SERIES = [("qwen3-8b-base", "Qwen3-8B (base)", BASE_GRAY),
          ("qwen3-8b-sft-v1", "+ LoRA v1 (2 epochs)", BLUE),
          ("qwen3-8b-sft-v2", "+ LoRA v2 (6 epochs)", ORANGE)]
STRATS = [("zero_shot", "Zero-shot"), ("instruction", "Instruction"), ("one_shot", "One-shot"),
          ("completion", "Completion"), ("cot", "Chain-of-thought")]


def meter_by_strategy():
    m = pd.read_csv(RES / "meter/group_scores.csv")
    t = 100 * m.groupby(["model", "strategy"])["mean_accuracy"].mean().unstack()

    fig, ax = plt.subplots(figsize=(9, 5.4))
    h = 0.26
    for i, (key, name) in enumerate(STRATS):
        y0 = len(STRATS) - 1 - i
        for j, (model, label, color) in enumerate(SERIES):
            y = y0 + (1 - j) * (h + 0.02)           # 2px-ish surface gap between bars
            v = t.loc[model, key]
            ax.barh(y, v, height=h, color=color, label=label if i == 0 else None)
            ax.text(v + 1, y, f"{v:.0f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(STRATS)))
    ax.set_yticklabels([n for _, n in STRATS][::-1])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Meter accuracy (% of hemistichs in the requested meter)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=10,
              handlelength=1.2, columnspacing=1.4)
    fig.suptitle("Fine-tuning lifts meter accuracy from 14% to 79-84%, whatever the prompt",
                 x=0.02, ha="left", fontsize=13.5, fontweight="bold", y=0.985)
    fig.text(0.02, 0.915, "128 prompts per strategy; meter scored on the 7 classical forms with a ParsBERT classifier.",
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "meter_by_strategy.png")
    plt.close(fig)


def trajectory():
    hist = json.load(open(RES / "trajectory/loss_history.json"))
    ev1 = [(h["epoch"], h["eval_loss"]) for h in hist["run1_v1"] if "eval_loss" in h]
    ev2 = [(2 + h["epoch"], h["eval_loss"]) for h in hist["run2_v2"] if "eval_loss" in h]
    tr = [(h["epoch"], h["loss"]) for h in hist["run1_v1"] if "loss" in h] + \
         [(2 + h["epoch"], h["loss"]) for h in hist["run2_v2"] if "loss" in h]

    m = pd.read_csv(RES / "trajectory/meter_group_scores.csv")
    acc = 100 * m.groupby("model")["mean_accuracy"].mean()
    steps = acc.index.str.extract(r"step(\d+)")[0].astype(int).values
    ep = 2 + steps / 777                          # 777 optimizer steps per epoch

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1], "hspace": 0.32})
    a1.plot(ep, acc.values, color=BLUE, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5)
    a1.set_ylabel("Meter accuracy (%)")
    a1.set_ylim(65, 90)
    a1.set_title("Meter accuracy keeps rising after epoch 2 ...", loc="left", fontsize=11.5,
                 fontweight="bold")
    a1.text(ep[0] + 0.05, acc.values[0] - 2.2, f"{acc.values[0]:.0f}", fontsize=9.5, color=INK2)
    i = acc.values.argmax()
    a1.text(ep[i], acc.values[i] + 1.2, f"{acc.values[i]:.0f}", fontsize=9.5, color=INK2, ha="center")

    a2.plot(*zip(*tr), color="#b5b5b5", lw=1.2, label="Training loss")
    a2.plot(*zip(*(ev1 + ev2)), color=ORANGE, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5,
            label="Validation loss")
    a2.set_ylabel("Loss")
    a2.set_xlabel("Epochs over the 49,684 training samples")
    a2.set_title("... while validation loss turns upward", loc="left", fontsize=11.5,
                 fontweight="bold")
    a2.legend(frameon=False, loc="lower left", fontsize=10)

    for ax in (a1, a2):
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for x, name in ((2, "v1"), (6, "v2")):
            ax.axvline(x, color=INK2, lw=0.8, ls=(0, (3, 3)))
        ax.set_xlim(0, 6.15)
    for x, name in ((2, "v1 released"), (6, "v2 released")):
        a1.text(x - 0.05, 88.5, name, ha="right", va="top", fontsize=9.5, color=INK2)
    a1.text(0.1, 80, "Measured in run 2 only:\n64 prompts x 5 strategies,\nre-generated at each\ncheckpoint",
            fontsize=9, color=INK2)
    fig.savefig(FIG / "training_trajectory.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    meter_by_strategy()
    trajectory()
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))
