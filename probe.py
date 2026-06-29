# probe.py — linear-probe signer/lighting decodability in 3 representations
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from model import TemporalHead

CACHE  = "features_dinov2_s14_reg4.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def linear_probe(X, target, n_classes, name):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, C=1.0))
    acc = cross_val_score(clf, X, target, cv=skf, scoring="accuracy")
    chance = 100.0 / n_classes
    print(f"  {name:26s}: {acc.mean()*100:5.2f}% ± {acc.std()*100:4.2f}"
          f"   (chance {chance:4.0f}%)  {acc.mean()*100 - chance:+5.1f} above")
    return acc.mean() * 100


@torch.no_grad()
def extract_repr(ckpt_tmpl, use_jed, feats, signer_t):
    reps = torch.zeros(len(feats), 256)
    box = {}
    for k in range(5):                       # out-of-fold extraction
        model = TemporalHead(use_jed=use_jed).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_tmpl.format(k + 1)))
        model.eval()
        hk = model.norm.register_forward_hook(
            lambda m, i, o: box.__setitem__('z', o.detach()))
        idx = (signer_t == k).nonzero(as_tuple=True)[0]
        model(feats[idx].to(DEVICE), 0.0)
        reps[idx] = box['z'].cpu()
        hk.remove()
    return reps.numpy()


def main():
    blob   = torch.load(CACHE)
    feats  = blob["features"]                # [200,16,384]
    signer = blob["signer"].numpy()
    light  = blob["light"].numpy()

    raw  = feats.mean(dim=1).numpy()         # [200,384] raw DINOv2
    base = extract_repr("checkpoints_frozen/fold{}_baseline.pt", False, feats, blob["signer"])
    jed  = extract_repr("checkpoints_frozen/fold{}_JED.pt",      True,  feats, blob["signer"])

    print("\n=== SIGNER decodability (5-way) — lower = more signer-invariant ===")
    linear_probe(raw,  signer, 5, "Raw DINOv2")
    linear_probe(base, signer, 5, "Baseline head")
    linear_probe(jed,  signer, 5, "JED head")

    print("\n=== LIGHTING decodability (2-way) — lower = more lighting-invariant ===")
    linear_probe(raw,  light, 2, "Raw DINOv2")
    linear_probe(base, light, 2, "Baseline head")
    linear_probe(jed,  light, 2, "JED head")


if __name__ == "__main__":
    main()
