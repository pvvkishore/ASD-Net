# train.py — 5-fold leave-one-signer-out over cached DINOv2 features
import json, math, random, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import TemporalHead

# ── Config ──────────────────────────────────────────────────────────
CACHE     = "features_dinov2_s14_reg4.pt"
USE_JED   = True           # JED on: dual-GRL disentanglement
EPOCHS    = 60
WARMUP    = 5
BATCH     = 32
LR        = 1e-3
WD        = 0.05
LABEL_SM  = 0.1
NOISE_REL = 0.05           # feature-noise std as fraction of feature std
MASK_FR   = 2              # random frames zeroed per clip (of 16)
LAMBD_MAX = 1.0            # GRL strength cap (only used if USE_JED)
GAMMA     = 10.0           # GRL ramp steepness
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ── In-memory feature dataset (with train-time augmentation) ─────────
class FeatDS(Dataset):
    def __init__(self, feats, y, sg, lt, idx, train):
        self.f = feats[idx]; self.y = y[idx]
        self.sg = sg[idx];   self.lt = lt[idx]
        self.train = train

    def __len__(self): return len(self.f)

    def __getitem__(self, i):
        f = self.f[i].clone()                      # [T, D]
        if self.train:
            f = f + torch.randn_like(f) * (f.std() * NOISE_REL)
            if MASK_FR > 0:
                m = torch.randperm(f.size(0))[:MASK_FR]
                f[m] = 0
        return f, self.y[i], self.sg[i], self.lt[i]


def lr_at(epoch):
    if epoch < WARMUP:
        return (epoch + 1) / WARMUP
    p = (epoch - WARMUP) / max(1, EPOCHS - WARMUP)
    return 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate(model, loader):
    model.eval(); correct = total = 0
    for f, y, _, _ in loader:
        f, y = f.to(DEVICE), y.to(DEVICE)
        logits, _, _ = model(f, 0.0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def train_fold(feats, y, sg, lt, tr_idx, te_idx, total_steps):
    model = TemporalHead(use_jed=USE_JED).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    ce = nn.CrossEntropyLoss(label_smoothing=LABEL_SM)

    tr = DataLoader(FeatDS(feats, y, sg, lt, tr_idx, True),
                    batch_size=BATCH, shuffle=True)
    te = DataLoader(FeatDS(feats, y, sg, lt, te_idx, False),
                    batch_size=BATCH, shuffle=False)

    accs, best, best_ep, step = [], 0.0, 0, 0
    for ep in range(EPOCHS):
        model.train()
        for f, yb, sgb, ltb in tr:
            f, yb = f.to(DEVICE), yb.to(DEVICE)
            sgb, ltb = sgb.to(DEVICE), ltb.to(DEVICE)
            # DANN-style GRL ramp
            p = step / max(1, total_steps)
            lambd = LAMBD_MAX * (2.0 / (1.0 + math.exp(-GAMMA * p)) - 1.0)
            logits, s_log, l_log = model(f, lambd)
            loss = ce(logits, yb)
            if USE_JED:
                loss = loss + ce(s_log, sgb) + ce(l_log, ltb)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
        sched.step()
        a = evaluate(model, te); accs.append(a)
        if a > best: best, best_ep = a, ep + 1

    final = accs[-1]
    last10 = float(np.mean(accs[-10:]))
    return best, best_ep, final, last10, model.state_dict()


def main():
    set_seed(SEED)
    blob = torch.load(CACHE)
    feats = blob["features"]                       # [200,16,384]
    y, sg, lt = blob["class"], blob["signer"], blob["light"]
    print(f"Loaded {CACHE} | features {tuple(feats.shape)} | USE_JED={USE_JED}\n")

    import os; os.makedirs("checkpoints_frozen", exist_ok=True)
    steps_per_epoch = math.ceil(160 / BATCH)
    total_steps = steps_per_epoch * EPOCHS

    rows = []
    for k in range(5):                              # leave signer k out
        tr_idx = (sg != k).nonzero(as_tuple=True)[0]
        te_idx = (sg == k).nonzero(as_tuple=True)[0]
        best, bep, final, last10, sd = train_fold(
            feats, y, sg, lt, tr_idx, te_idx, total_steps)
        tag = "JED" if USE_JED else "baseline"
        torch.save(sd, f"checkpoints_frozen/fold{k+1}_{tag}.pt")
        rows.append((best, bep, final, last10))
        print(f"Fold {k+1} | test S{k+1} | best {best:5.2f}% (ep {bep:2d}) "
              f"| final {final:5.2f}% | last10 {last10:5.2f}%")

    best_a  = np.array([r[0] for r in rows])
    final_a = np.array([r[2] for r in rows])
    l10_a   = np.array([r[3] for r in rows])
    print("\n" + "=" * 60)
    print(f"  MEAN best     : {best_a.mean():5.2f}% ± {best_a.std():.2f}")
    print(f"  MEAN final    : {final_a.mean():5.2f}% ± {final_a.std():.2f}")
    print(f"  MEAN last-10  : {l10_a.mean():5.2f}% ± {l10_a.std():.2f}   <- honest paper number")
    print("=" * 60)
    print(f"  (prior from-scratch JELD-Net: 14.50% ± 1.87%)")

    json.dump({"use_jed": USE_JED,
               "folds": rows,
               "mean_best": float(best_a.mean()),
               "mean_final": float(final_a.mean()),
               "mean_last10": float(l10_a.mean())},
              open(f"results_{'jed' if USE_JED else 'baseline'}.json", "w"),
              indent=2)


if __name__ == "__main__":
    main()
