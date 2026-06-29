# make_figures.py — publication figures from saved ASD-Net artifacts
import os, json, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, confusion_matrix
from model_jed import ASDNet

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 120})
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "figures"; os.makedirs(OUT, exist_ok=True)
C_BASE, C_JED = "#8A8780", "#1D9E75"

blob  = torch.load("features_dinov2_s14_reg4.pt", map_location="cpu")
feats = blob["features"]; y = blob["class"]; sg = blob["signer"]; lt = blob["light"]
idx2cls = {v: k for k, v in blob["class_to_idx"].items()}
classes = [idx2cls[i] for i in range(len(idx2cls))]
preds = np.load("predictions_final.npz")
res   = json.load(open("results_consolidated.json"))


def load_model(arm, k):
    m = ASDNet().to(DEVICE)
    m.load_state_dict(torch.load(f"checkpoints_final/{arm}_fold{k+1}.pt", map_location=DEVICE))
    m.eval(); return m


@torch.no_grad()
def late_repr(model, fb):
    _, late = model.backbone(fb.to(DEVICE)); return late.cpu().numpy()


def agg_preds(arm):
    P = np.concatenate([preds[f"{arm}_fold{k+1}_pred"] for k in range(5)])
    T = np.concatenate([preds[f"{arm}_fold{k+1}_true"] for k in range(5)])
    return P, T


def probe_value(Z, t):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return cross_val_score(clf, Z, t, cv=skf).mean() * 100


def fig_tsne():
    k = 0
    tr = (sg != k).nonzero(as_tuple=True)[0]
    yt, st = y[tr].numpy(), sg[tr].numpy()
    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    for c, (arm, title) in enumerate([("baseline", "Baseline"), ("jed", "ASD-Net")]):
        Z = late_repr(load_model(arm, k), feats[tr])
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(Z)
        ax[0, c].scatter(emb[:, 0], emb[:, 1], c=yt, cmap="tab20", s=20)
        ax[0, c].set_title(f"{title} — coloured by sign class")
        for s in np.unique(st):
            mk = st == s
            ax[1, c].scatter(emb[mk, 0], emb[mk, 1], s=20, label=f"S{s+1}")
        ax[1, c].set_title(f"{title} — coloured by signer")
        ax[1, c].legend(fontsize=8, loc="best")
        for r in (0, 1): ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    fig.suptitle("t-SNE of clip representations (fold-1 training set, S2–S5)", y=0.99)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_tsne.png", bbox_inches="tight"); plt.close(fig)
    print("  fig1_tsne.png")


def fig_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    for ax, (arm, title) in zip(axes, [("baseline", "Baseline"), ("jed", "ASD-Net")]):
        P, T = agg_preds(arm)
        cm = confusion_matrix(T, P, labels=range(20)).astype(float)
        cm /= cm.sum(1, keepdims=True).clip(min=1)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(20)); ax.set_yticks(range(20))
        ax.set_xticklabels(classes, rotation=90, fontsize=7); ax.set_yticklabels(classes, fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{title}  (acc {(P==T).mean()*100:.1f}%)")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    fig.savefig(f"{OUT}/fig2_confusion.png", bbox_inches="tight"); plt.close(fig)
    print("  fig2_confusion.png")


def fig_f1():
    fig, ax = plt.subplots(figsize=(12, 5)); xs = np.arange(20); w = 0.4
    for off, (arm, title, col) in enumerate([("baseline", "Baseline", C_BASE), ("jed", "ASD-Net", C_JED)]):
        P, T = agg_preds(arm)
        f1 = f1_score(T, P, labels=range(20), average=None, zero_division=0)
        ax.bar(xs + (off - 0.5) * w, f1, w, label=title, color=col)
    ax.set_xticks(xs); ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_ylabel("F1 score"); ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title("Per-class F1 (5-fold aggregated)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_per_class_f1.png", bbox_inches="tight"); plt.close(fig)
    print("  fig3_per_class_f1.png")


@torch.no_grad()
def fig_probe():
    out = {a: {"s": [], "l": []} for a in ("baseline", "jed")}
    for arm in ("baseline", "jed"):
        for k in range(5):
            tr = (sg != k).nonzero(as_tuple=True)[0]
            Z = late_repr(load_model(arm, k), feats[tr])
            out[arm]["s"].append(probe_value(Z, sg[tr].numpy()))
            out[arm]["l"].append(probe_value(Z, lt[tr].numpy()))
    fig, ax = plt.subplots(figsize=(7.5, 5)); xs = np.arange(2); w = 0.38
    b = [np.mean(out["baseline"]["s"]), np.mean(out["baseline"]["l"])]
    be = [np.std(out["baseline"]["s"]), np.std(out["baseline"]["l"])]
    j = [np.mean(out["jed"]["s"]), np.mean(out["jed"]["l"])]
    je = [np.std(out["jed"]["s"]), np.std(out["jed"]["l"])]
    ax.bar(xs - 0.5*w, b, w, yerr=be, capsize=4, label="Baseline", color=C_BASE)
    ax.bar(xs + 0.5*w, j, w, yerr=je, capsize=4, label="ASD-Net", color="#D85A30")
    ax.axhline(25, ls="--", c="gray", lw=1); ax.axhline(50, ls=":", c="gray", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(["Signer\n(chance 25%)", "Lighting\n(chance 50%)"])
    ax.set_ylabel("Linear-probe decodability (%)"); ax.set_ylim(0, 108); ax.legend()
    ax.set_title("Nuisance-factor decodability (lower = more invariant)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_probe.png", bbox_inches="tight"); plt.close(fig)
    print(f"  fig4_probe.png   [signer {b[0]:.1f}->{j[0]:.1f} | lighting {b[1]:.1f}->{j[1]:.1f}]")


def fig_accuracy():
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.arange(5); w = 0.38
    for off, (arm, title, col) in enumerate([("baseline", "Baseline", C_BASE), ("jed", "ASD-Net", C_JED)]):
        accs = [(preds[f"{arm}_fold{k+1}_pred"] == preds[f"{arm}_fold{k+1}_true"]).mean()*100 for k in range(5)]
        ax[0].bar(xs + (off - 0.5)*w, accs, w, label=title, color=col)
    ax[0].set_xticks(xs); ax[0].set_xticklabels([f"S{i+1}" for i in range(5)])
    ax[0].set_ylabel("Test accuracy (%)"); ax[0].set_ylim(0, 100); ax[0].legend()
    ax[0].set_title("Per-signer accuracy (leave-one-signer-out)")
    bl = np.array(res["per_fold"]["baseline"]["last10"]); jl = np.array(res["per_fold"]["jed"]["last10"])
    ax[1].bar([0, 1], [bl.mean(), jl.mean()], yerr=[bl.std(), jl.std()], capsize=6,
              color=[C_BASE, C_JED], width=0.55)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Baseline", "ASD-Net"])
    ax[1].set_ylabel("Mean accuracy, last-10 (%)"); ax[1].set_ylim(0, 100)
    ax[1].set_title(f"Mean ± std   ({bl.mean():.1f}±{bl.std():.1f}  vs  {jl.mean():.1f}±{jl.std():.1f})")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_accuracy.png", bbox_inches="tight"); plt.close(fig)
    print("  fig5_accuracy.png")


@torch.no_grad()
def fig_temporal():
    T = feats.shape[1]; imp = np.zeros((feats.shape[0], T))
    for k in range(5):
        te = (sg == k).nonzero(as_tuple=True)[0]; m = load_model("jed", k)
        fb = feats[te].to(DEVICE); _, late = m.backbone(fb)
        bp = torch.softmax(m.classify(late), 1); yb = y[te]
        base = bp[torch.arange(len(te)), yb].cpu().numpy()
        for t in range(T):
            fo = fb.clone(); fo[:, t, :] = 0
            _, lo = m.backbone(fo); po = torch.softmax(m.classify(lo), 1)
            imp[te.numpy(), t] = base - po[torch.arange(len(te)), yb].cpu().numpy()
    mi = imp.mean(0)
    fig, ax = plt.subplots(figsize=(9, 4)); xs = np.arange(1, T + 1)
    ax.bar(xs, mi, color="#534AB7", alpha=0.85)
    ax.errorbar(xs, mi, yerr=imp.std(0)/np.sqrt(imp.shape[0]), fmt="none", ecolor="gray", capsize=3)
    ax.set_xticks(xs); ax.set_xlabel("Sampled frame index (1-16, onset -> offset)")
    ax.set_ylabel("Delta true-class probability when occluded")
    ax.set_title("Temporal frame importance (ASD-Net, occlusion)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_temporal.png", bbox_inches="tight"); plt.close(fig)
    print("  fig6_temporal.png")


if __name__ == "__main__":
    print("Writing figures to ./figures/ ...")
    fig_tsne(); fig_confusion(); fig_f1(); fig_probe(); fig_accuracy(); fig_temporal()
    print("\nDone - 6 figures in ./figures/")
