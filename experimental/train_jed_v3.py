# train_jed_v3.py — JED stability fix: lambda-cap sweep + grad-clip + inline probe (1 fold)
import math, random, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from model import TemporalHead

CACHE      = "features_dinov2_s14_reg4.pt"
DIAG_FOLD  = 0
EPOCHS     = 60
WARMUP     = 5
BATCH      = 32
LR         = 1e-3
WD         = 0.05
LABEL_SM   = 0.1
NOISE_REL  = 0.05
MASK_FR    = 2
ADV_W      = 1.0
GAMMA      = 10.0
RAMP_FRAC  = 0.40          # lambda reaches its cap by 40% of training, then HOLDS
GRAD_CLIP  = 1.0           # damp the adversarial limit-cycle
LAMBD_CAPS = [0.3, 0.5, 0.7]
SEED       = 42
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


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
def eval_all(model, loader):
    model.eval(); c=s=l=n=0
    for f,y,sg,lt in loader:
        f,y,sg,lt=f.to(DEVICE),y.to(DEVICE),sg.to(DEVICE),lt.to(DEVICE)
        logits,s_log,l_log=model(f,0.0)
        c+=(logits.argmax(1)==y).sum().item()
        s+=(s_log.argmax(1)==sg).sum().item(); l+=(l_log.argmax(1)==lt).sum().item()
        n+=y.size(0)
    return 100*c/n, 100*s/n, 100*l/n


@torch.no_grad()
def extract_repr(model, loader):
    model.eval(); box={}; reps=[]; sgs=[]; lts=[]
    h=model.norm.register_forward_hook(lambda m,i,o: box.__setitem__('z',o.detach()))
    for f,y,sg,lt in loader:
        model(f.to(DEVICE),0.0); reps.append(box['z'].cpu())
        sgs.append(sg); lts.append(lt)
    h.remove()
    return torch.cat(reps).numpy(), torch.cat(sgs).numpy(), torch.cat(lts).numpy()


def probe(X, t, k):
    skf=StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return cross_val_score(clf, X, t, cv=skf).mean()*100


def run_cap(cap, feats, y, sg, lt, tr_idx, te_idx, total):
    set_seed(SEED)
    model=TemporalHead(use_jed=True).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_at)
    ce=nn.CrossEntropyLoss(label_smoothing=LABEL_SM)
    tr=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,True),batch_size=BATCH,shuffle=True)
    tr_clean=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,False),batch_size=BATCH,shuffle=False)
    te=DataLoader(FeatDS(feats,y,sg,lt,te_idx,False),batch_size=BATCH,shuffle=False)

    step=0; te_hist=[]
    for ep in range(EPOCHS):
        model.train()
        for f,yb,sgb,ltb in tr:
            f,yb,sgb,ltb=f.to(DEVICE),yb.to(DEVICE),sgb.to(DEVICE),ltb.to(DEVICE)
            p=min(1.0, step/(total*RAMP_FRAC))
            lam=cap*(2/(1+math.exp(-GAMMA*p))-1)
            logits,s_log,l_log=model(f,lam)
            loss=ce(logits,yb)+ADV_W*(ce(s_log,sgb)+ce(l_log,ltb))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step(); step+=1
        sched.step()
        teC,_,_=eval_all(model,te); te_hist.append(teC)

    trC,trS,trL=eval_all(model,tr_clean)
    last10=float(np.mean(te_hist[-10:])); best=max(te_hist)
    Xtr,sgtr,lttr=extract_repr(model, tr_clean)
    p_sg=probe(Xtr, sgtr, 4); p_lt=probe(Xtr, lttr, 2)
    return trC,trS,trL,best,last10,p_sg,p_lt


def main():
    blob=torch.load(CACHE)
    feats,y,sg,lt=blob["features"],blob["class"],blob["signer"],blob["light"]
    k=DIAG_FOLD
    tr_idx=(sg!=k).nonzero(as_tuple=True)[0]; te_idx=(sg==k).nonzero(as_tuple=True)[0]
    total=math.ceil(len(tr_idx)/BATCH)*EPOCHS
    print(f"DIAG fold {k+1} (S{k+1}) | grad_clip={GRAD_CLIP} ramp_frac={RAMP_FRAC}")
    print("chance: probe_S=25% (4 train signers)  probe_L=50%\n")
    print(f"{'cap':>4} | {'trC':>5} {'trS':>5} {'trL':>5} | {'teBest':>6} {'teL10':>5} | {'probeS':>6} {'probeL':>6}")
    print("-"*62)
    for cap in LAMBD_CAPS:
        r=run_cap(cap, feats,y,sg,lt, tr_idx,te_idx, total)
        print(f"{cap:4.1f} | {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f} | "
              f"{r[3]:6.1f} {r[4]:5.1f} | {r[5]:6.1f} {r[6]:6.1f}")
    print("\nWIN = probeS near 25 AND probeL near 50 (info truly gone) WHILE teL10 stays high")
    print("If probeL stays high at every cap -> GRL placement can't durably remove it (revisit)")


if __name__=="__main__":
    main()
