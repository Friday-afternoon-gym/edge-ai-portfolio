"""Plot measured quality, size and ARM throughput for the same llama.cpp build."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Sample:
    name: str
    file_bytes: int
    ppl: float
    pp: float
    tg: float

    @property
    def objectives(self):
        return self.file_bytes, self.ppl, -self.tg


def dominates(a: Sample, b: Sample) -> bool:
    pairs = list(zip(a.objectives, b.objectives))
    return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)


def load(path: Path) -> list[Sample]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        samples = [Sample(row["model"], int(row["file_bytes"]), float(row["ppl"]),
                          float(row["pp128_token_s"]), float(row["tg32_token_s"])) for row in rows]
    if not samples or len({s.name for s in samples}) != len(samples):
        raise ValueError("Expected a nonempty table with unique model names")
    return samples


def render(samples: list[Sample], out: Path) -> None:
    names = {"f16":"F16","q4_0":"Q4_0","q4_k_m":"Q4_K_M",
             "iq4_nl":"IQ4_NL","edge_mix":"Mixed","h32_q4":"H32 Q4_0"}
    colors = {"f16":"#4c6682","q4_0":"#b86523","q4_k_m":"#6d51a2",
              "iq4_nl":"#087f73","edge_mix":"#236ac1","h32_q4":"#ae4e75"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    fig.subplots_adjust(left=.09, right=.97, top=.82, bottom=.2, wspace=.16)
    fig.suptitle("Qwen2.5-0.5B · Atlas ARM quantization trade-offs",
                 x=.09, y=.96, ha="left", fontsize=17, fontweight="bold")
    fig.text(.09,.89,"Five baseline configurations and the matched H32 retest · ARM 3 threads",
             color="#43556b", fontsize=10)
    for ax, xlabel in zip(axes, ("GGUF file size (MiB)","Decode TG32 (tokens/s)")):
        ax.set_xlabel(xlabel)
        ax.grid(color="#dbe3eb", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.margins(x=.14,y=.22)
    axes[0].set_ylabel("Held-out perplexity (lower is better)")
    left_label = {"iq4_nl":(9,12),"edge_mix":(16,-2),"q4_k_m":(15,-23),"h32_q4":(9,7)}
    right_label = {"iq4_nl":(10,-22),"edge_mix":(12,11),"q4_k_m":(-3,-31),"q4_0":(-6,10),"h32_q4":(-7,-11)}
    for ax, x_axis, reverse in ((axes[0], lambda v:v.file_bytes/(1<<20), False),
                                (axes[1], lambda v:v.tg, True)):
        frontier=[]
        best=float("inf")
        for point in sorted(samples,key=x_axis,reverse=reverse):
            if point.ppl < best:
                frontier.append(point)
                best=point.ppl
        ax.plot([x_axis(v) for v in frontier],[v.ppl for v in frontier],
                color="#a8b8c6", linestyle="--", linewidth=1, zorder=1)
    for sample in samples:
        color=colors.get(sample.name,"#436884")
        label=names.get(sample.name,sample.name)
        for ax,x,offsets in (
            (axes[0],sample.file_bytes/(1<<20),left_label),
            (axes[1],sample.tg,right_label),
        ):
            ax.scatter(x,sample.ppl,c=color,s=77,edgecolors="white",linewidths=.8,zorder=3)
            dx,dy=offsets.get(sample.name,(9,7))
            ax.annotate(label,(x,sample.ppl),xytext=(dx,dy),textcoords="offset points",
                        ha="right" if dx<0 else "left",va="center",color=color,fontsize=9,
                        arrowprops=dict(arrowstyle="-",color=color,lw=.6) if abs(dy)>9 else None)
    fig.text(.09,.06,"PPL: WikiText-2 test, 16 × 512-token blocks on x86. Dashed lines connect measured pairwise frontiers.",
             color="#43556b",fontsize=9)
    fig.savefig(out,dpi=180,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("metrics",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    values=load(args.metrics)
    render(values,args.output)
    print("Observed 3-objective frontier (GGUF bytes, PPL, TG32):")
    for sample in values:
        peers=[peer.name for peer in values if peer!=sample and dominates(peer,sample)]
        print(f"{sample.name}: "+(", ".join(peers) if peers else "non-dominated"))

