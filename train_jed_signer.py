# train_jed_signer.py — signer-only strong-adversary JED, all 5 folds + per-fold probe
import math, random, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from model_jed import JEDNet, grad_reverse

CACHE     = "features_dinov2_s14_reg4.pt"
EPOCHS    = 60; WARMUP = 5; BATCH = 32
EXT_LR    = 1e-3; ADV_LR = 2e-3; WD = 0.05; LABEL_SM = 0.1
NOISE_REL = 0.05; MASK_FR = 2
ADV_W     = 1.0; LAMBD_CAP = 0.7; GAMMA = 10.0; RAMP_FRAC = 0.40
GRAD_CLIP = 1.0; K_ADV = 5; REINIT_EVERY = 15
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class FeatDS(Dataset):
    def __init__(self, feats, y, sg, lt, idx, train):
        self.f=feats[idx]; self.y=y[idx]; self.sg=sg[idx]; self.lt=lt[idx]; self.train=train
    def __len__(self): return len(self.f)
    def __getitem__(self, i):
        f=self.f[i].clone()
        if self.train:
            f=f+torch.randn_like(f)*(f.std()*NOISE_REL)
            if MASK_FR>0:
                m=torch.randperm(f.size(0))[:MASK_FR]; f[m]=0
        return f, self.y[i], self.sg[i], self.lt[i]


def lr_at(ep):
    if ep<WARMUP: return (ep+1)/WARMUP
    p=(ep-WARMUP)/max(1,EPOCHS-WARMUP); return 0.5*(1+math.cos(math.pi*p))


@torch.no_grad()
def eval_class(model, loader):
    model.eval(); c=n=0
    for f,y,_,_ in loader:
        f,y=f.to(DEVICE),y.to(DEVICE)
        _,late=model.backbone(f)
        c+=(model.classify(late).argmax(1)==y).sum().item(); n+=y.size(0)
    return 100*c/n


@torch.no_grad()
def get_repr(model, loader):
    model.eval(); L=[];SG=[]
    for f,y,sg,lt in loader:
        _,late=model.backbone(f.to(DEVICE)); L.append(late.cpu()); SG.append(sg)
    return torch.cat(L).numpy(), torch.cat(SG).numpy()


def probe(X,t):
    skf=StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return cross_val_score(clf,X,t,cv=skf).mean()*100


def sig_adv_params(model):
    return list(model.adv["e_s"].parameters()) + list(model.adv["l_s"].parameters())

def reinit_sig(model):
    for key in ["e_s","l_s"]:
        for m in model.adv[key].modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5**0.5)
                if m.bias is not None: nn.init.zeros_(m.bias)


def train_fold(feats,y,sg,lt,tr_idx,te_idx):
    set_seed(SEED)
    model=JEDNet().to(DEVICE)
    opt_ext=torch.optim.AdamW(model.extractor_params(), lr=EXT_LR, weight_decay=WD)
    opt_adv=torch.optim.AdamW(sig_adv_params(model), lr=ADV_LR, weight_decay=0.0)
    sched=torch.optim.lr_scheduler.LambdaLR(opt_ext, lr_at)
    ce=nn.CrossEntropyLoss(label_smoothing=LABEL_SM); cea=nn.CrossEntropyLoss()
    tr=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,True),batch_size=BATCH,shuffle=True)
    tr_clean=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,False),batch_size=BATCH,shuffle=False)
    te=DataLoader(FeatDS(feats,y,sg,lt,te_idx,False),batch_size=BATCH,shuffle=False)
    total=math.ceil(len(tr_idx)/BATCH)*EPOCHS; step=0; hist=[]
    for ep in range(EPOCHS):
        if ep>0 and ep%REINIT_EVERY==0: reinit_sig(model)
        model.train()
        for f,yb,sgb,ltb in tr:
            f,yb,sgb=f.to(DEVICE),yb.to(DEVICE),sgb.to(DEVICE)
            with torch.no_grad():
                early_d,late_d=model.backbone(f)
            for _ in range(K_ADV):
                aes,_,als,_=model.adv_forward(early_d,late_d)
                a_loss=cea(aes,sgb)+cea(als,sgb)
                opt_adv.zero_grad(); a_loss.backward(); opt_adv.step()
            p=min(1.0, step/(total*RAMP_FRAC)); lam=LAMBD_CAP*(2/(1+math.exp(-GAMMA*p))-1)
            early,late=model.backbone(f)
            cls_loss=ce(model.classify(late),yb)
            re,rl=grad_reverse(early,lam),grad_reverse(late,lam)
            aes,_,als,_=model.adv_forward(re,rl)
            conf=cea(aes,sgb)+cea(als,sgb)
            loss=cls_loss+ADV_W*conf
            opt_ext.zero_grad(); opt_adv.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.extractor_params(), GRAD_CLIP)
            opt_ext.step(); step+=1
        sched.step(); hist.append(eval_class(model,te))
    L,SGv=get_repr(model,tr_clean)
    return max(hist), float(np.mean(hist[-10:])), probe(L,SGv)


def main():
    blob=torch.load(CACHE)
    feats,y,sg,lt=blob["features"],blob["class"],blob["signer"],blob["light"]
    print(f"Signer-only strong-adversary JED | K_ADV={K_ADV} cap={LAMBD_CAP}")
    print("baseline: 84.55% last10 | signer probe chance = 25%\n")
    print(f"{'fold':>4} | {'best':>5} {'last10':>6} | {'sigProbe':>8}")
    print("-"*32)
    bests=[]; l10s=[]; probes=[]
    for k in range(5):
        tr_idx=(sg!=k).nonzero(as_tuple=True)[0]; te_idx=(sg==k).nonzero(as_tuple=True)[0]
        b,l10,pr=train_fold(feats,y,sg,lt,tr_idx,te_idx)
        bests.append(b); l10s.append(l10); probes.append(pr)
        print(f"  S{k+1} | {b:5.1f} {l10:6.1f} | {pr:8.1f}")
    print("-"*32)
    print(f" MEAN | {np.mean(bests):5.1f} {np.mean(l10s):6.1f} | {np.mean(probes):8.1f}")
    print(f"  STD | {np.std(bests):5.1f} {np.std(l10s):6.1f} | {np.std(probes):8.1f}")
    print(f"\n  baseline last10 84.55 ± 7.57  | signer probe chance 25%")
    print(f"  Interpretation: probe near 25 = signer durably removed across folds")
    print(f"                  last10 near 84.55 = removal at no accuracy cost")


if __name__=="__main__":
    main()
