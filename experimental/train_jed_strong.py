# train_jed_strong.py — strong-adversary JED: inner-loop retraining + multi-point GRL + inline probe
import math, random, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from model_jed import JEDNet, grad_reverse

CACHE        = "features_dinov2_s14_reg4.pt"
DIAG_FOLD    = 0
EPOCHS       = 60
WARMUP       = 5
BATCH        = 32
EXT_LR       = 1e-3
ADV_LR       = 2e-3
WD           = 0.05
LABEL_SM     = 0.1
NOISE_REL    = 0.05
MASK_FR      = 2
ADV_W        = 1.0
LAMBD_CAP    = 0.7
GAMMA        = 10.0
RAMP_FRAC    = 0.40
GRAD_CLIP    = 1.0
K_ADV        = 5          # inner-loop adversary steps per extractor step
REINIT_EVERY = 15         # epochs
SEED         = 42
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"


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
def eval_adv(model, loader):
    model.eval(); es=el=ls=ll=n=0
    for f,y,sg,lt in loader:
        f,sg,lt=f.to(DEVICE),sg.to(DEVICE),lt.to(DEVICE)
        early,late=model.backbone(f)
        aes,ael,als,allg=model.adv_forward(early,late)
        es+=(aes.argmax(1)==sg).sum().item(); el+=(ael.argmax(1)==lt).sum().item()
        ls+=(als.argmax(1)==sg).sum().item(); ll+=(allg.argmax(1)==lt).sum().item()
        n+=sg.size(0)
    return 100*es/n,100*el/n,100*ls/n,100*ll/n


@torch.no_grad()
def get_repr(model, loader):
    model.eval(); E=[];L=[];SG=[];LT=[]
    for f,y,sg,lt in loader:
        early,late=model.backbone(f.to(DEVICE))
        E.append(early.cpu());L.append(late.cpu());SG.append(sg);LT.append(lt)
    return (torch.cat(E).numpy(),torch.cat(L).numpy(),
            torch.cat(SG).numpy(),torch.cat(LT).numpy())


def probe(X,t):
    skf=StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return cross_val_score(clf,X,t,cv=skf).mean()*100


def main():
    set_seed(SEED)
    blob=torch.load(CACHE)
    feats,y,sg,lt=blob["features"],blob["class"],blob["signer"],blob["light"]
    k=DIAG_FOLD
    tr_idx=(sg!=k).nonzero(as_tuple=True)[0]; te_idx=(sg==k).nonzero(as_tuple=True)[0]

    model=JEDNet().to(DEVICE)
    opt_ext=torch.optim.AdamW(model.extractor_params(), lr=EXT_LR, weight_decay=WD)
    opt_adv=torch.optim.AdamW(model.adv_params(), lr=ADV_LR, weight_decay=0.0)
    sched=torch.optim.lr_scheduler.LambdaLR(opt_ext, lr_at)
    ce=nn.CrossEntropyLoss(label_smoothing=LABEL_SM)
    cea=nn.CrossEntropyLoss()

    tr=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,True),batch_size=BATCH,shuffle=True)
    tr_clean=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,False),batch_size=BATCH,shuffle=False)
    te=DataLoader(FeatDS(feats,y,sg,lt,te_idx,False),batch_size=BATCH,shuffle=False)
    total=math.ceil(len(tr_idx)/BATCH)*EPOCHS; step=0

    print(f"DIAG fold {k+1} (S{k+1}) | K_ADV={K_ADV} cap={LAMBD_CAP} reinit={REINIT_EVERY}")
    print("adv cols = co-trained adversary acc (chance: S~25, L=50)\n")
    print(f"{'ep':>3} | {'teC':>5} | {'eS':>4} {'eL':>4} {'lS':>4} {'lL':>4}")
    print("-"*34)

    for ep in range(EPOCHS):
        if ep>0 and ep%REINIT_EVERY==0:
            model.reinit_adv()
        model.train()
        for f,yb,sgb,ltb in tr:
            f,yb,sgb,ltb=f.to(DEVICE),yb.to(DEVICE),sgb.to(DEVICE),ltb.to(DEVICE)
            # --- inner loop: make adversary strong on frozen features ---
            with torch.no_grad():
                early_d,late_d=model.backbone(f)
            for _ in range(K_ADV):
                aes,ael,als,allg=model.adv_forward(early_d,late_d)
                a_loss=cea(aes,sgb)+cea(ael,ltb)+cea(als,sgb)+cea(allg,ltb)
                opt_adv.zero_grad(); a_loss.backward(); opt_adv.step()
            # --- outer: extractor fools the strong adversary ---
            p=min(1.0, step/(total*RAMP_FRAC))
            lam=LAMBD_CAP*(2/(1+math.exp(-GAMMA*p))-1)
            early,late=model.backbone(f)
            cls_loss=ce(model.classify(late),yb)
            re,rl=grad_reverse(early,lam),grad_reverse(late,lam)
            aes,ael,als,allg=model.adv_forward(re,rl)
            conf=cea(aes,sgb)+cea(ael,ltb)+cea(als,sgb)+cea(allg,ltb)
            loss=cls_loss+ADV_W*conf
            opt_ext.zero_grad(); opt_adv.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.extractor_params(), GRAD_CLIP)
            opt_ext.step(); step+=1
        sched.step()
        if ep==0 or (ep+1)%5==0 or ep==EPOCHS-1:
            teC=eval_class(model,te); es,el,ls,ll=eval_adv(model,tr_clean)
            print(f"{ep+1:>3} | {teC:5.1f} | {es:4.0f} {el:4.0f} {ls:4.0f} {ll:4.0f}")

    E,L,SGv,LTv=get_repr(model,tr_clean)
    print("\n=== FINAL FRESH-PROBE durable-removal test (chance: S=25, L=50) ===")
    print(f"  EARLY : signer {probe(E,SGv):5.1f}%   lighting {probe(E,LTv):5.1f}%")
    print(f"  LATE  : signer {probe(L,SGv):5.1f}%   lighting {probe(L,LTv):5.1f}%")
    print(f"\n  test class acc (S{k+1}): {eval_class(model,te):.1f}%   (baseline S1 was 72.5)")
    print("\n  WIN  = LATE probes near chance AND test acc held")
    print("  PART = signer drops, lighting stays high (lighting inseparable)")
    print("  FAIL = both stay high even vs strong adversary (not adversarially removable)")


if __name__=="__main__":
    main()
