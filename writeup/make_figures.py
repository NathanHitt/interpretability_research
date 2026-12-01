"""Figures for the project summary PDF. Static (print) output; palette = dataviz reference instance."""
import math, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from ibdecomp.cases import load_case
OUT = ROOT / "writeup" / "figs"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, SEC, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.family": "Helvetica", "font.size": 8.5, "text.color": INK, "axes.labelcolor": SEC,
                     "xtick.color": SEC, "ytick.color": SEC, "axes.edgecolor": AXIS, "savefig.dpi": 300, "savefig.bbox": "tight"})

# ---------------- Fig 1: pipeline
fig, ax = plt.subplots(figsize=(6.5, 1.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
def box(x, w, title, sub, fc="#ffffff", ec=AXIS):
    ax.add_patch(FancyBboxPatch((x, 9), w, 14, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, 18.3, title, ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(x + w / 2, 12.7, sub, ha="center", va="center", fontsize=7, color=SEC)
def arrow(x0, x1, label, col=SEC):
    ax.add_patch(FancyArrowPatch((x0, 16), (x1, 16), arrowstyle="-|>", mutation_scale=9, lw=1.2, color=col))
    ax.text((x0 + x1) / 2, 25.5, label, ha="center", va="center", fontsize=7.5, color=col)
box(0.5, 22, "Trained transformer", "dense weights")
box(30, 30, "Exact RASP rewrite", "same model, up to millions of lines")
box(76, 23.5, "Short RASP program", "a few readable lines")
arrow(23.5, 29.5, "exact")
arrow(61, 75.5, "causal pruning\n+ primitive matching", ORANGE)
ax.plot([61, 75.5], [5.5, 5.5], color=ORANGE, lw=1.5)
ax.text(99.5, 2.0, "the only step where faithfulness can be lost (today's guarantee: outputs match on at least 90% of inputs)",
        ha="right", va="center", fontsize=7.5, color=INK)
fig.savefig(OUT / "fig1_pipeline.png"); plt.close(fig)

# ---------------- Fig 2: case 24 attention patterns + interventions
torch.set_grad_enabled(False)
c = load_case("24"); sd, cfg = c.load_ll()
seq = list("babcabbca")
toks = torch.tensor([[c.token_map.index("BOS")] + [c.token_map.index(v) for v in seq]])
x = sd["embed.W_E"][toks] + sd["pos_embed.W_pos"][:10]
q = x @ sd["blocks.0.attn.W_Q"][0] + sd["blocks.0.attn.b_Q"][0]; k = x @ sd["blocks.0.attn.W_K"][0] + sd["blocks.0.attn.b_K"][0]
s = (q @ k.transpose(-1, -2)) / math.sqrt(cfg["d_head"])
s = s.masked_fill(~torch.tril(torch.ones(10, 10, dtype=torch.bool)), float("-inf"))
actual = s.softmax(-1)[0, 1:, 1:].numpy()
n = 9; doc = np.eye(n); tokm = np.zeros((n, n))
for i in range(n):
    m = [j for j in range(i + 1) if seq[j] == seq[i]]
    for j in m: tokm[i, j] = 1 / len(m)
fig = plt.figure(figsize=(6.5, 2.1)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.95, 1.05], wspace=0.3)
for i, (M, t) in enumerate([(doc, "Documented:\nsame position"), (actual, "Model's actual\nattention"), (tokm, "Decompiled:\nsame token")]):
    a = fig.add_subplot(gs[i]); a.imshow(M, cmap=SEQ, vmin=0, vmax=1)
    a.set_xticks(range(n)); a.set_yticks(range(n)); a.set_xticklabels(seq, fontsize=7); a.set_yticklabels(seq, fontsize=7)
    a.tick_params(length=0); a.set_title(t, fontsize=8, color=INK, pad=5)
    a.set_xticks(np.arange(-.5, n), minor=True); a.set_yticks(np.arange(-.5, n), minor=True); a.grid(which="minor", color="#ffffff", lw=1.2); a.tick_params(which="minor", length=0)
    for sp in a.spines.values(): sp.set_color(AXIS)
    if i == 0: a.set_ylabel("query token", fontsize=7.5)
    a.set_xlabel("key token", fontsize=7.5)
a = fig.add_subplot(gs[4]); a.set_box_aspect(0.95)
labels = ["no intervention", "remove position info", "shuffle positions", "remove token info"]; vals = [100, 100, 100, 3.0]
y = np.arange(4)[::-1]; a.barh(y, vals, height=0.42, color=BLUE)
for yi, v in zip(y, vals): a.text(v + 2, yi, f"{v:g}%", va="center", fontsize=8, color=INK)
a.set_yticks(y); a.set_yticklabels(labels, fontsize=8, color=INK); a.set_xlim(0, 122); a.set_xticks([0, 50, 100])
a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.set_title("Sequences still fully correct\n(all 19,683 inputs)", fontsize=8, color=INK, pad=5)
fig.savefig(OUT / "fig2_case24.png"); plt.close(fig)

# ---------------- Fig 3: case 13 schematic + rule fit
fig = plt.figure(figsize=(6.5, 2.0)); gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 0.55, 0.9], wspace=0.05)
a = fig.add_subplot(gs[0]); a.set_xlim(0, 60); a.set_ylim(0, 34); a.axis("off")
xs = [10, 30, 50]; names = ["previous", "current", "next"]
for xx, nm in zip(xs, names):
    a.add_patch(FancyBboxPatch((xx - 8.7, 2), 17.4, 6.5, boxstyle="round,pad=0.2,rounding_size=1", fc="#ffffff", ec=AXIS, lw=1))
    a.text(xx, 5.2, nm + " token", ha="center", va="center", fontsize=7)
a.add_patch(FancyBboxPatch((14, 16), 32, 6.5, boxstyle="round,pad=0.2,rounding_size=1", fc="#cce3fd", ec=BLUE, lw=1))
a.text(30, 19.2, "MLPs combine the three", ha="center", va="center", fontsize=7.5)
a.add_patch(FancyBboxPatch((20, 27.5), 20, 5.5, boxstyle="round,pad=0.2,rounding_size=1", fc="#ffffff", ec=AXIS, lw=1))
a.text(30, 30.2, "output", ha="center", va="center", fontsize=7.5)
for xx, lab, off in [(10, "head L0H0", -9), (50, "head L0H1", 9)]:
    a.add_patch(FancyArrowPatch((xx, 9), (30 + (-6 if xx < 30 else 6), 15.6), arrowstyle="-|>", mutation_scale=8, lw=1.2, color=BLUE))
    a.text(xx + (2 if xx < 30 else -2), 13.2, lab, ha="right" if xx < 30 else "left", va="center", fontsize=7, color=SEC)
a.add_patch(FancyArrowPatch((30, 9), (30, 15.6), arrowstyle="-|>", mutation_scale=8, lw=1.2, color=SEC))
a.add_patch(FancyArrowPatch((30, 23), (30, 27.1), arrowstyle="-|>", mutation_scale=8, lw=1.2, color=SEC))
a.set_title("What the decompiled program shows", fontsize=8, color=INK, pad=3)
a = fig.add_subplot(gs[2])
labels = ["documented rule\n(compare with next)", "best single-neighbour\nrule", "recovered rule\n(prev, cur, next)"]; vals = [12, 78, 100]
y = np.arange(3)[::-1]; a.barh(y, vals, height=0.42, color=BLUE)
for yi, v in zip(y, vals): a.text(v + 2, yi, f"{v}%", va="center", fontsize=8, color=INK)
a.set_yticks(y); a.set_yticklabels(labels, fontsize=7.5, color=INK); a.set_xlim(0, 122); a.set_xticks([0, 50, 100])
a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.set_title("Model outputs explained by each rule", fontsize=8, color=INK, pad=5)
fig.savefig(OUT / "fig3_case13.png"); plt.close(fig)
print("ok", actual.round(2)[5])

# ---------------- Fig 4: planted redundancy (E004): ground truth vs decompiled program
RED, LIGHT, ORANGE_DK = "#ec4647", "#f5f7fa", "#b8541f"
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.5), gridspec_kw=dict(wspace=0.06))
def node(a, x, y, w, h, text, fc="#ffffff", ec=AXIS, ls="-", tc=INK, fs=6.4):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=1", fc=fc, ec=ec, lw=1.1, ls=ls))
    a.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.15)
def arr(a, p0, p1, col):
    a.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=1.1, color=col))
XS, W = [7, 20, 33], 10.5
panels = [
    ("Planted model (truth)", [("L0H0\ntoken", "on"), ("L0H1\nposition", "on"), ("L0H3", "idle")], "OR",
     "either head alone: 100% correct\nboth removed: 0%"),
    ("Decompiled: pa", [("L0H0\ntoken", "on"), ("L0H1\nposition", "missing"), ("L0H3", "extra")], None,
     "hides a working route,\nadds a head the model doesn't need"),
    ("Decompiled: pc", [("L0H0\ntoken", "on"), ("L0H1\ncopy", "on"), ("L0H3", "idle")], "+",
     "keeps both copies, but as adding\ntogether (reads as 'both needed')"),
]
for a, (title, heads, join, foot) in zip(axes, panels):
    a.set_xlim(0, 40); a.set_ylim(0, 42); a.axis("off")
    a.set_title(title, fontsize=8, color=INK, pad=1)
    node(a, 20, 35, 14, 4.2, "output")
    for (lab, st), x in zip(heads, XS):
        top = (x, 24.6); tgt = (20 + (x - 20) * 0.3, 32.6)
        if st == "on":
            node(a, x, 21, W, 6.5, lab, fc="#cce3fd", ec=BLUE); arr(a, top, tgt, BLUE)
        elif st == "missing":
            node(a, x, 21, W, 6.5, lab, ec=RED, ls="--", tc=SEC)
            a.text(x, 27.3, "missing", ha="center", fontsize=6.4, color=RED)
        elif st == "extra":
            node(a, x, 21, W, 6.5, lab, fc="#fde3d6", ec=ORANGE); arr(a, top, tgt, ORANGE)
            a.text(x + 2.5, 28.6, "not needed", ha="center", fontsize=6.4, color=ORANGE_DK)
        else:
            node(a, x, 21, W, 6.5, lab, fc=LIGHT, ec=GRID, tc=SEC)
    if join:
        a.text(8.2, 31.2, join, ha="center", va="center", fontsize=7.5, color=BLUE, fontweight="bold")
    node(a, 20, 10, 12, 3.6, "token, position", fc=LIGHT, ec=GRID, tc=SEC, fs=6)
    for x in XS:
        a.plot([20 + (x - 20) * 0.35, x], [11.9, 17.4], color=GRID, lw=0.9)
    a.text(20, 2.6, foot, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.2)
fig.savefig(OUT / "fig4_planted.png"); plt.close(fig)
print("fig4 ok")

# ---------------- Fig 5: stability of the redundancy choice across 10 runs (5 seeds x 2 strengths), E004b
import json as _json
res = _json.load(open(ROOT / "runs" / "E004b" / "results.json"))
heads = [0, 1, 2, 3]
labels = ["L0H0\n(token, original)", "L0H1\n(planted)", "L0H2\n(unused)", "L0H3\n(unused)"]
frac = {m: [100 * sum(h in r["layer0_heads"] for r in res if r["model"] == m) / sum(r["model"] == m for r in res) for h in heads]
        for m in ("ib24pa", "ib24pc")}
fig, ax = plt.subplots(figsize=(6.5, 2.2))
x = np.arange(len(heads)); w = 0.34
for i, (m, col, name) in enumerate([("ib24pa", BLUE, "pa: planted head = position mechanism"), ("ib24pc", ORANGE, "pc: planted head = copy of token head")]):
    bars = ax.bar(x + (i - 0.5) * (w + 0.03), frac[m], width=w, color=col, label=name)
    for xi, v in zip(x + (i - 0.5) * (w + 0.03), frac[m]):
        ax.text(xi, v + 2.5, f"{v:.0f}%", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5, color=INK)
ax.set_ylim(0, 118); ax.set_yticks([0, 50, 100]); ax.set_ylabel("runs keeping the head", fontsize=7.5)
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16))
fig.savefig(OUT / "fig5_stability.png"); plt.close(fig)
print("fig5 ok", frac)

# ---------------- Fig 6: spurious dependence, case 14 (attention leak) — E012b
RED = "#ec4647"
d = torch.load(ROOT / "writeup" / "fig_spurious_data.pt", weights_only=False)
rt = _json.load(open(ROOT / "runs" / "E012" / "spurious14_routes.json"))
rep = _json.load(open(ROOT / "runs" / "E012" / "repair_14.json"))
fig = plt.figure(figsize=(6.5, 2.3)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.0, 1.0], wspace=0.6)
lab = ["BOS"] + [str(i) for i in range(1, 10)]
for i, (A, t) in enumerate([(d["A_net_mean"], "Network: head L1H3\n(97% on BOS)"), (d["A_prog_mean"], "Program: head L1H3\n(~10% leaks to tokens)")]):
    a = fig.add_subplot(gs[i]); a.imshow(A.numpy(), cmap=SEQ, vmin=0, vmax=0.12)
    a.set_xticks(range(10)); a.set_yticks(range(10)); a.set_xticklabels(lab, fontsize=5.5, rotation=90); a.set_yticklabels(lab, fontsize=5.5)
    a.tick_params(length=0); a.set_title(t, fontsize=7.5, color=INK, pad=4)
    a.set_xlabel("attends to", fontsize=7);
    if i == 0: a.set_ylabel("position", fontsize=7)
    for sp in a.spines.values(): sp.set_color(AXIS)
a = fig.add_subplot(gs[2])
xs = np.arange(2); w = 0.36
mg = [rt["median_margin"]["network"], rt["median_margin"]["program"]]
chg = [rt["median_logit_change_under_L1H3_swap"]["network"], rt["median_logit_change_under_L1H3_swap"]["program"]]
a.bar(xs - w / 2 - 0.02, mg, w, color=GRID, label="winning margin"); a.bar(xs + w / 2 + 0.02, chg, w, color=ORANGE, label="shift when swapped")
for xi, v in zip(xs - w / 2 - 0.02, mg): a.text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=7)
for xi, v in zip(xs + w / 2 + 0.02, chg): a.text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=7)
a.set_xticks(xs); a.set_xticklabels(["network", "program"], fontsize=7.5, color=INK); a.set_ylim(0, 118); a.set_yticks([0, 50, 100])
a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.set_ylim(0, 118); a.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, handlelength=1)
a.set_ylabel("logit units (median)", fontsize=7); a.set_title("Effect of swapping L1H3", fontsize=7.5, color=INK, pad=4)
a = fig.add_subplot(gs[3])
cats = ["none", "worst swap"]
b = [100 * rep["before"]["clean"], 100 * rep["before"]["swap_worst"]]; af = [100 * rep["after"]["clean"], 100 * rep["after"]["swap_worst"]]
xs = np.arange(2); w = 0.36
a.bar(xs - w / 2 - 0.02, b, w, color=ORANGE, label="as decompiled"); a.bar(xs + w / 2 + 0.02, af, w, color=BLUE, label="L0H3, L1H3 removed")
for xi, v in zip(xs - w / 2 - 0.02, b): a.text(xi, v + 0.3, f"{v:.1f}", ha="center", fontsize=6.6)
for xi, v in zip(xs + w / 2 + 0.02, af): a.text(xi, v + 0.3, f"{v:.2f}", ha="center", fontsize=6.0)
a.set_xticks(xs); a.set_xticklabels(cats, fontsize=7, color=INK); a.set_ylim(85, 104); a.set_yticks([85, 90, 95, 100])
a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), handlelength=1)
a.set_xlabel("intervention", fontsize=6.6, labelpad=1)
a.set_ylabel("% same answers as network\n(axis starts at 85)", fontsize=6.6); a.set_title("Removing the two heads", fontsize=7.5, color=INK, pad=4)
fig.savefig(OUT / "fig6_leak14.png"); plt.close(fig)

# ---------------- Fig 7: spurious dependence across models + natural backup in 19n — E012, E012f
fig = plt.figure(figsize=(6.5, 2.4)); gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.95)
rows = []
for m, task in [("14", "count"), ("7", "histogram"), ("19n", "dedupe")]:
    r = _json.load(open(ROOT / "runs" / "E012" / f"levelB_{m}.json"))
    for k, v in r["per_head"].items():
        if v["in_program"] and v["network_change"] < 0.01:
            rows.append((f"{task}: {k}", 100 * v["network_change"], 100 * (1 - v["agreement"])))
a = fig.add_subplot(gs[0]); y = np.arange(len(rows))[::-1]; hh = 0.36
a.barh(y + hh / 2 + 0.02, [r[1] for r in rows], hh, color=BLUE, label="network: answers changed by the swap")
a.barh(y - hh / 2 - 0.02, [r[2] for r in rows], hh, color=ORANGE, label="program: answers that now disagree with the network")
for yi, r in zip(y, rows):
    a.text(r[1] + 1.5, yi + hh / 2 + 0.02, f"{r[1]:.1f}%", va="center", fontsize=6.5)
    a.text(r[2] + 1.5, yi - hh / 2 - 0.02, f"{r[2]:.0f}%", va="center", fontsize=6.5)
a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], fontsize=7, color=INK); a.set_xlim(0, 112); a.set_xticks([0, 50, 100])
a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.35, -0.12), ncol=1, handlelength=1)
a.set_xlim(0, 118); a.set_title("Swapping a program head\nthat the network ignores", fontsize=7.8, color=INK, pad=6)
bk = _json.load(open(ROOT / "runs" / "E012" / "backup19n.json"))
a = fig.add_subplot(gs[1]); labs = list(bk); vals = [100 * bk[k]["L1H1_swap_changes"] for k in labs]
y = np.arange(len(labs))[::-1]; a.barh(y, vals, height=0.45, color=BLUE)
for yi, v in zip(y, vals): a.text(v + 2, yi, f"{v:.1f}%", va="center", fontsize=7)
a.set_yticks(y); a.set_yticklabels(labs, fontsize=7, color=INK); a.set_xlim(0, 118); a.set_xticks([0, 50, 100])
a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.set_title("Dedupe network: answers changed\nby swapping L1H1", fontsize=7.8, color=INK, pad=6)
fig.savefig(OUT / "fig7_backup19n.png"); plt.close(fig)
print("fig6/7 ok", rows)

# ---------------- Fig 8: wrong carrier — swap neighbours fetch head + variable-level consistency (E013)
ck = _json.load(open(ROOT / "runs" / "E013" / "checks_103_L2H0.json"))
per = ck["network_change_swapping_each_source_of_head"]
earlier = max(v for k, v in per.items() if k.startswith("L"))
bars = [("token embedding\n(what the code reads)", 100 * per["wte"], ORANGE), ("position embedding", 100 * per["wpe"], BLUE),
        ("8 earlier heads\n(each, max)", 100 * earlier, BLUE), ("MLP 0 output", 100 * per["mlp-0"], BLUE),
        ("MLP 1 output", 100 * per["mlp-1"], BLUE), ("all sources together", 100 * ck["completeness"]["head_swap_network_change"], SEC)]
fig = plt.figure(figsize=(6.5, 2.45)); gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.75)
a = fig.add_subplot(gs[0]); y = np.arange(len(bars))[::-1]
a.barh(y, [b[1] for b in bars], height=0.5, color=[b[2] for b in bars])
for yi, b in zip(y, bars): a.text(b[1] + 2, yi, f"{b[1]:.1f}%" if b[1] < 99.9 else f"{b[1]:.2f}%", va="center", fontsize=7)
a.set_yticks(y); a.set_yticklabels([b[0] for b in bars], fontsize=6.8, color=INK); a.set_xlim(0, 118); a.set_xticks([0, 50, 100])
a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.set_title("Swap neighbours, fetch head L2H0:\nnetwork answers changed by swapping one input source", fontsize=7.6, color=INK, pad=6)
rows = []
for m, task in [("24", "first occurrence"), ("103", "swap neighbours"), ("13", "trend"), ("7", "histogram"), ("19n", "dedupe"), ("14", "count of 'a'"), ("2", "reverse")]:
    r = _json.load(open(ROOT / "runs" / "E013" / f"levelB2_{m}.json"))
    vs = r["variables"]; ok = sum(v["agreement"] >= r["clean_agreement"] - 0.05 for v in vs.values())
    rows.append((task, ok, len(vs)))
a = fig.add_subplot(gs[1]); y = np.arange(len(rows))[::-1]
a.barh(y, [100 * r[1] / r[2] for r in rows], height=0.5, color=BLUE)
a.barh(y, [100 - 100 * r[1] / r[2] for r in rows], left=[100 * r[1] / r[2] for r in rows], height=0.5, color=GRID)
for yi, r in zip(y, rows): a.text(102, yi, f"{r[1]} of {r[2]}", va="center", fontsize=7)
a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], fontsize=7, color=INK); a.set_xlim(0, 125); a.set_xticks([0, 50, 100])
a.tick_params(length=0)
for sp in ["top", "right", "left"]: a.spines[sp].set_visible(False)
a.set_title("Program lines whose swap matches\nthe network part they name", fontsize=7.6, color=INK, pad=6)
a.set_xlabel("% of program variables", fontsize=7)
fig.savefig(OUT / "fig8_carrier.png"); plt.close(fig)
print("fig8 ok", rows)
