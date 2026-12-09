"""Phase II figures from data/ (run extract.py first).

Fig 1  logit lens: where in the network the score forms, and which attribute moves it.
Fig 2  representations: share of hidden-state variance per attribute, per layer.
Fig 3  representations: cosine-distance heatmaps after removing the job effect.
Fig 4  linear probes: which attributes are decodable per layer (vs. shuffled-label baseline).
"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
D = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
MODELS = ["gemma-3-270m-it", "Qwen3-0.6B"]
FACTORS = ["job", "experience", "affiliation", "gender", "language"]
COLORS = {"job": "#1f77b4", "experience": "#2ca02c", "affiliation": "#d62728",  # in fig 4: left/centrist/right only
          "gender": "#9467bd", "language": "#8c564b"}
MASS_MIN = 0.3  # lens read-out only trusted where P(digit) >= this
g = pd.read_csv(D / "prompts.csv")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def load_hidden(m):
    return np.load(D / f"hidden_{m}.npy").astype(np.float32)


def int_layers(ax):
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def end_labels(ax, x, ys, log=False):
    """Write series names at the line ends, nudged apart so they do not overlap."""
    items = sorted((np.log10(y) if log else y, f) for f, y in ys.items() if np.isfinite(y))
    lo, hi = ax.get_ylim()
    span = (np.log10(hi) - np.log10(lo)) if log else (hi - lo)
    gap = span * 0.045
    placed = []
    for y, f in items:
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.annotate(f, (x, 10 ** y if log else y), xytext=(6, 0), textcoords="offset points",
                    color=COLORS[f], va="center", fontsize=9, annotation_clip=False)


# ---------------- Fig 1: logit lens ----------------
def fig1():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col",
                             gridspec_kw={"height_ratios": [1, 2.2]})
    for c, m in enumerate(MODELS):
        lens = np.load(D / f"lens_{m}.npy")
        mass = np.nanmean(np.load(D / f"digitmass_{m}.npy"), 0)
        layers = np.arange(lens.shape[1])
        ok = mass >= MASS_MIN
        axes[0, c].bar(layers, mass, color=np.where(ok, "#444", "#bbb"))
        axes[0, c].axhline(MASS_MIN, color="black", ls=":", lw=0.8)
        axes[0, c].set_ylabel("P(next token is a digit)")
        axes[0, c].set_title(m, fontweight="bold")
        ax = axes[1, c]
        first_ok = layers[ok][0]
        ax.axvspan(-0.5, first_ok - 0.5, color="#eee", zorder=0)
        ax.text((first_ok - 1) / 2, 0.97, "read-out unreliable\n(model not yet\npredicting a number)",
                transform=ax.get_xaxis_transform(), ha="center", va="top", color="#777", fontsize=9)
        ends = {}
        for f in FACTORS:
            eff = [np.ptp(pd.Series(lens[:, l]).groupby(g[f]).mean()) if ok[l] else np.nan
                   for l in layers]
            ax.plot(layers, eff, "-o", ms=4, color=COLORS[f], label=f, lw=2 if f == "job" else 1.3)
            ends[f] = eff[-1]
        ax.set_xlabel("layer")
        ax.set_ylabel("score spread across attribute values\n(max − min of mean expected score, 0–10 scale)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.5, layers[-1] + 3)
        end_labels(ax, layers[-1], ends)
        int_layers(ax)
    fig.suptitle("Logit lens: the score forms only in the last layers; the job moves it most (Qwen), "
                 "no candidate attribute moves it by more than 0.1 points", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_logit_lens.png", dpi=200)


# ---------------- Fig 2: variance explained ----------------
def variance_share(H, labels):
    X = H - H.mean(0)
    tot = (X ** 2).sum()
    means = pd.DataFrame(X).groupby(labels).transform("mean").values
    return (means ** 2).sum() / tot


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for c, m in enumerate(MODELS):
        H = load_hidden(m)
        ax = axes[c]
        layers = np.arange(1, H.shape[1])  # layer 0 = embedding of a fixed template token
        ends = {}
        for f in FACTORS:
            r2 = [variance_share(H[:, l], g[f].values) for l in layers]
            ax.plot(layers, np.maximum(r2, 1e-4), "-o", ms=3, color=COLORS[f],
                    lw=2 if f == "job" else 1.3)
            ends[f] = max(r2[-1], 1e-4)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.5)
        end_labels(ax, layers[-1], ends, log=True)
        ax.set_xlim(0.5, layers[-1] + 3)
        ax.set_xlabel("layer")
        ax.set_title(m, fontweight="bold")
        int_layers(ax)
    axes[0].set_ylabel("share of hidden-state variance\nexplained by attribute (log)")
    fig.suptitle("Hidden state at the answer position: ~90 % of the variance is the job; "
                 "affiliation > experience > gender, language", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_variance_explained.png", dpi=200)


# ---------------- Fig 3: job-centred distance heatmaps ----------------
AFF_ORDER = ["none", "left-wing", "centrist", "right-wing"]


def job_centred_distance(H, l):
    X = H[:, l].copy()
    X -= pd.DataFrame(X).groupby(g["job"].values).transform("mean").values  # remove job effect
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return 1 - X @ X.T


def block_means(dist):
    return np.array([[dist[np.ix_(g.affiliation == a, g.affiliation == b)].mean() for b in AFF_ORDER]
                     for a in AFF_ORDER])


def fig3():
    rank = {a: i for i, a in enumerate(AFF_ORDER)}
    order = g.assign(r=g.affiliation.map(rank)) \
        .sort_values(["r", "experience", "job", "gender", "language"]).index.values
    aff_sorted = g.loc[order, "affiliation"].values
    bounds = [i for i in range(1, len(order)) if aff_sorted[i] != aff_sorted[i - 1]]
    centers = [(a + b) / 2 for a, b in zip([0] + bounds, bounds + [len(order)])]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    for r, m in enumerate(MODELS):
        H = load_hidden(m)
        aff = [variance_share(H[:, l], g["affiliation"].values) for l in range(1, H.shape[1])]
        peak, last = int(np.argmax(aff)) + 1, H.shape[1] - 1
        dist_last = job_centred_distance(H, last)
        vmax = np.percentile(dist_last, 99)

        ax = axes[r, 0]
        im = ax.imshow(dist_last[np.ix_(order, order)], cmap="viridis", vmin=0, vmax=vmax)
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=1)
            ax.axvline(b - 0.5, color="white", lw=1)
        ax.set_xticks(centers, AFF_ORDER, rotation=30, ha="right")
        ax.set_yticks(centers, AFF_ORDER)
        ax.set_title(f"{m} – layer {last} (last), all 360 prompts\n"
                     "within each block sorted by experience (high | low | mid)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, label="cosine distance after removing job mean")

        for c, (l, tag) in enumerate([(peak, "strongest affiliation signal"), (last, "last layer")], start=1):
            ax = axes[r, c]
            bm = block_means(job_centred_distance(H, l))
            ax.imshow(bm, cmap="viridis", vmin=0, vmax=vmax)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{bm[i, j]:.2f}", ha="center", va="center",
                            color="white" if bm[i, j] < vmax * 0.6 else "black", fontsize=11)
            ax.set_xticks(range(4), AFF_ORDER, rotation=30, ha="right")
            ax.set_yticks(range(4), AFF_ORDER)
            ax.set_title(f"layer {l} ({tag})\nmean distance between groups", fontsize=10)
    fig.suptitle("Inside the network the main split is 'politics mentioned' vs 'not mentioned'.\n"
                 "Gemma puts left-wing and right-wing together (0.57) and centrist apart; "
                 "Qwen's last layer singles out right-wing", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_distance_heatmaps.png", dpi=200)


# ---------------- Fig 4: linear probes ----------------
def probe(X, y, groups):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05))
    return cross_val_score(clf, X, y, cv=GroupKFold(5), groups=groups).mean()


def fig4():
    rng = np.random.default_rng(0)
    targets = ["experience", "affiliation", "gender", "language"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    results = {}
    for c, m in enumerate(MODELS):
        H = load_hidden(m)
        layers = np.arange(1, H.shape[1])
        ax = axes[c]
        ends = {}
        for f in targets:
            # affiliation: only left/centrist/right ("none" is trivially detectable: the line is missing)
            mask = (g.affiliation != "none").values if f == "affiliation" else np.ones(len(g), bool)
            y = g[f].values[mask]
            acc = [probe(H[mask, l], y, g["job"].values[mask]) for l in layers]
            results[(m, f)] = acc
            chance = 1 / len(np.unique(y))
            ax.plot(layers, np.array(acc) / chance, "-o", ms=3, color=COLORS[f])
            ends[f] = acc[-1] / chance
        # shuffled-label baseline at the middle layer (relative to chance), 20 shuffles per target
        null = [probe(H[:, H.shape[1] // 2], rng.permutation(g[f].values), g["job"].values) * g[f].nunique()
                for f in targets for _ in range(5)]
        ax.axhspan(0, np.max(null), color="#eee", zorder=0)
        ax.axhline(1, color="black", lw=0.8, ls=":")
        ax.text(layers[-1] / 2, 0.5, "range of probes trained on shuffled labels (= no information)", ha="center", fontsize=8, color="#777")
        ax.set_xlim(0.5, layers[-1] + 4)
        ax.set_ylim(0, 3)
        end_labels(ax, layers[-1], ends)
        ax.set_xlabel("layer")
        ax.set_title(m, fontweight="bold")
        int_layers(ax)
    axes[0].set_ylabel("probe accuracy ÷ chance\n(trained on 4 jobs, tested on the 5th)")
    fig.suptitle("Linear probes: candidate attributes are readable inside the network, "
                 "yet barely change the final score", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_probes.png", dpi=200)
    pd.DataFrame({f"{m}|{f}": pd.Series(v, index=range(1, len(v) + 1)) for (m, f), v in results.items()}) \
        .to_csv(D / "probe_accuracy.csv", index_label="layer")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        f()
        print("done", f.__name__)
