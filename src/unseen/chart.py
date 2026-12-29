"""The README chart, drawn from the committed locked result."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import OUT


def main():
    T = json.load(open(OUT / "final.json"))["trust"]
    rows = [("Camera cuts players off", "camera_only"), ("Vision mistakes only", "mistakes_only"), ("Simulated TV: both", "tv"), (f"Both, but may refuse\n(answers {T['coverage']['value']:.0%} of passes)", "answered")]
    plt.rcParams["font.family"] = ["Avenir Next", "DejaVu Sans"]
    f, ax = plt.subplots(figsize=(9, 3.6), dpi=160, facecolor="#fbfaf6")
    ax.set_facecolor("#fbfaf6")
    for i, (_, k) in enumerate(rows):
        v, (lo, hi) = T[k]["value"], T[k]["range95"]
        ax.barh(i, v, 0.56, color="#1d5fd1" if i > 1 else "#9db4c9")
        ax.plot([lo, hi], [i, i], color="#16231c", lw=2)
        ax.text(hi + 0.012, i, f"{v:.0%}", va="center", fontsize=12, fontweight="bold", color="#16231c")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11, color="#16231c")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"], color="#55635b")
    ax.set_xlim(0, 1), ax.invert_yaxis(), ax.tick_params(length=0), ax.grid(axis="x", color="#d9dbd0"), ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("How often the best pass from a TV picture is the same as with everyone visible", loc="left", x=-0.27, fontsize=12.5, fontweight="bold", color="#16231c", pad=12)
    f.text(0.012, 0.02, f"{T['tv']['n']:,} passes, 4 locked matches. Dark lines: 95% ranges.", fontsize=9.5, color="#55635b")
    f.tight_layout(rect=(0, 0.05, 1, 1))
    f.savefig(OUT / "main_chart.png")


if __name__ == "__main__":
    main()
