# train_jed_v2.py — instrumented JED: per-epoch adversarial monitoring, single-fold diagnostic
import math, random, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import TemporalHead

CACHE       = "features_dinov2_s14_reg4.pt"
DIAG_FOLD   = 0           # held-out signer S1
EPOCHS      = 60
WARMUP      = 5
BATCH       = 32
LR          = 1e-3
WD          = 0.05
LABEL_SM    = 0.1
NOISE_REL   = 0.05
MASK_FR     = 2
LAMBD_MAX   = 1.0         # GRL strength on feature extractor   <-- TUNE NEXT
ADV_W       = 1.0         # weight on adversarial losses        <-- TUNE NEXT
GAMMA       = 10.0
PRINT_EVERY = 5
SEED        = 42
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"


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
        if s_log is not None:
            s+=(s_log.argmax(1)==sg).sum().item(); l+=(l_log.argmax(1)==lt).sum().item()
        n+=y.size(0)
    return 100*c/n, (100*s/n if s_log is not None else float('nan')), \
           (100*l/n if l_log is not None else float('nan'))


def main():
    set_seed(SEED)
    blob=torch.load(CACHE)
    feats,y,sg,lt=blob["features"],blob["class"],blob["signer"],blob["light"]
    k=DIAG_FOLD
    tr_idx=(sg!=k).nonzero(as_tuple=True)[0]
    te_idx=(sg==k).nonzero(as_tuple=True)[0]
    print(f"DIAG fold {k+1} (held-out S{k+1}) | train {len(tr_idx)} test {len(te_idx)}")
    print(f"LAMBD_MAX={LAMBD_MAX}  ADV_W={ADV_W}\n")

    model=TemporalHead(use_jed=True).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_at)
    ce=nn.CrossEntropyLoss(label_smoothing=LABEL_SM)

    tr=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,True),batch_size=BATCH,shuffle=True)
    tr_clean=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,False),batch_size=BATCH,shuffle=False)
    te=DataLoader(FeatDS(feats,y,sg,lt,te_idx,False),batch_size=BATCH,shuffle=False)

    steps_per=math.ceil(len(tr_idx)/BATCH); total=steps_per*EPOCHS; step=0
    print(f"{'ep':>3} | {'lam':>4} | {'tr_C':>5} {'tr_S':>5} {'tr_L':>5} | {'te_C':>5}")
    print("-"*42)
    for ep in range(EPOCHS):
        model.train()
        for f,yb,sgb,ltb in tr:
            f,yb,sgb,ltb=f.to(DEVICE),yb.to(DEVICE),sgb.to(DEVICE),ltb.to(DEVICE)
            p=step/max(1,total); lam=LAMBD_MAX*(2/(1+math.exp(-GAMMA*p))-1)
            logits,s_log,l_log=model(f,lam)
            loss=ce(logits,yb)+ADV_W*(ce(s_log,sgb)+ce(l_log,ltb))
            opt.zero_grad(); loss.backward(); opt.step(); step+=1
        sched.step()
        if ep==0 or (ep+1)%PRINT_EVERY==0 or ep==EPOCHS-1:
            trC,trS,trL=eval_all(model,tr_clean); teC,_,_=eval_all(model,te)
            cl=LAMBD_MAX*(2/(1+math.exp(-GAMMA*(step/total)))-1)
            print(f"{ep+1:>3} | {cl:4.2f} | {trC:5.1f} {trS:5.1f} {trL:5.1f} | {teC:5.1f}")
    print("\nchance: tr_S ~25% (4 signers in train), tr_L = 50%")
    print("HEALTHY GRL => tr_S and tr_L FALL toward chance while tr_C / te_C stay high")
    print("STUCK GRL   => tr_S / tr_L stay ~100% (raise LAMBD_MAX)")
    print("OVER-DISRUPT=> tr_S / tr_L fall BUT te_C also collapses (lower LAMBD_MAX / ADV_W)")


if __name__=="__main__":
    main()
