# consolidate.py — matched baseline vs signer-JED: same harness, matched probe, paired stats, saved artifacts
import os, json, math, random, csv, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy import stats
from model_jed import JEDNet, grad_reverse

CACHE     = "features_dinov2_s14_reg4.pt"
EPOCHS    = 60; WARMUP = 5; BATCH = 32
EXT_LR    = 1e-3; ADV_LR = 2e-3; WD = 0.05; LABEL_SM = 0.1
NOISE_REL = 0.05; MASK_FR = 2
ADV_W     = 1.0; LAMBD_CAP = 0.7; GAMMA = 10.0; RAMP_FRAC = 0.40
GRAD_CLIP = 1.0; K_ADV = 5; REINIT_EVERY = 15
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("checkpoints_final", exist_ok=True)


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


def sig_adv_params(m): return list(m.adv["e_s"].parameters())+list(m.adv["l_s"].parameters())
def reinit_sig(m):
    for key in ["e_s","l_s"]:
        for mod in m.adv[key].modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, a=5**0.5)
                if mod.bias is not None: nn.init.zeros_(mod.bias)


@torch.no_grad()
def eval_class(model, loader):
    model.eval(); c=n=0
    for f,y,_,_ in loader:
        f,y=f.to(DEVICE),y.to(DEVICE)
        _,late=model.backbone(f)
        c+=(model.classify(late).argmax(1)==y).sum().item(); n+=y.size(0)
    return 100*c/n


@torch.no_grad()
def test_preds(model, loader):
    model.eval(); P=[];Y=[]
    for f,y,_,_ in loader:
        _,late=model.backbone(f.to(DEVICE))
        P.append(model.classify(late).argmax(1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


@torch.no_grad()
def repr_train_signers(model, loader):
    model.eval(); L=[];SG=[]
    for f,y,sg,lt in loader:
        _,late=model.backbone(f.to(DEVICE)); L.append(late.cpu()); SG.append(sg)
    return torch.cat(L).numpy(), torch.cat(SG).numpy()


def probe(X, t):
    skf=StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return cross_val_score(clf, X, t, cv=skf).mean()*100


def train_fold(arm, feats, y, sg, lt, tr_idx, te_idx, k):
    set_seed(SEED)                                  # identical init/order for both arms
    model=JEDNet().to(DEVICE)
    opt_ext=torch.optim.AdamW(model.extractor_params(), lr=EXT_LR, weight_decay=WD)
    sched=torch.optim.lr_scheduler.LambdaLR(opt_ext, lr_at)
    ce=nn.CrossEntropyLoss(label_smoothing=LABEL_SM); cea=nn.CrossEntropyLoss()
    if arm=="jed":
        opt_adv=torch.optim.AdamW(sig_adv_params(model), lr=ADV_LR, weight_decay=0.0)

    tr=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,True),batch_size=BATCH,shuffle=True)
    tr_clean=DataLoader(FeatDS(feats,y,sg,lt,tr_idx,False),batch_size=BATCH,shuffle=False)
    te=DataLoader(FeatDS(feats,y,sg,lt,te_idx,False),batch_size=BATCH,shuffle=False)
    total=math.ceil(len(tr_idx)/BATCH)*EPOCHS; step=0; hist=[]

    for ep in range(EPOCHS):
        if arm=="jed" and ep>0 and ep%REINIT_EVERY==0: reinit_sig(model)
        model.train()
        for f,yb,sgb,ltb in tr:
            f,yb,sgb=f.to(DEVICE),yb.to(DEVICE),sgb.to(DEVICE)
            if arm=="jed":
                with torch.no_grad():
                    e_d,l_d=model.backbone(f)
                for _ in range(K_ADV):
                    aes,_,als,_=model.adv_forward(e_d,l_d)
                    al=cea(aes,sgb)+cea(als,sgb)
                    opt_adv.zero_grad(); al.backward(); opt_adv.step()
                p=min(1.0, step/(total*RAMP_FRAC)); lam=LAMBD_CAP*(2/(1+math.exp(-GAMMA*p))-1)
                early,late=model.backbone(f)
                loss=ce(model.classify(late),yb)
                aes,_,als,_=model.adv_forward(grad_reverse(early,lam),grad_reverse(late,lam))
                loss=loss+ADV_W*(cea(aes,sgb)+cea(als,sgb))
                opt_ext.zero_grad(); opt_adv.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.extractor_params(), GRAD_CLIP); opt_ext.step()
            else:
                _,late=model.backbone(f)
                loss=ce(model.classify(late),yb)
                opt_ext.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.extractor_params(), GRAD_CLIP); opt_ext.step()
            step+=1
        sched.step(); hist.append(eval_class(model,te))

    torch.save(model.state_dict(), f"checkpoints_final/{arm}_fold{k+1}.pt")
    L,SGv=repr_train_signers(model,tr_clean); pr=probe(L,SGv)
    P,Y=test_preds(model,te)
    return max(hist), float(np.mean(hist[-10:])), pr, P, Y


def paired_report(name, a, b, higher_better, chance=None):
    a,b=np.array(a),np.array(b); d=a-b
    t,pt=stats.ttest_rel(a,b)
    try:
        w,pw=stats.wilcoxon(a,b)
    except Exception:
        w,pw=float('nan'),float('nan')
    cohen=d.mean()/ (d.std(ddof=1)+1e-9)
    print(f"\n{name}")
    print(f"  arm A (JED)      : {a.mean():6.2f} ± {a.std(ddof=1):4.2f}")
    print(f"  arm B (baseline) : {b.mean():6.2f} ± {b.std(ddof=1):4.2f}")
    if chance is not None: print(f"  chance level     : {chance}")
    print(f"  mean diff (A-B)  : {d.mean():+6.2f}   Cohen's d = {cohen:+.2f}")
    print(f"  paired t         : t={t:+.3f}  p={pt:.4f}")
    print(f"  Wilcoxon         : W={w}  p={pw:.4f}  (n=5; low power)")
    sig = "SIGNIFICANT" if pt<0.05 else "not significant"
    print(f"  verdict          : {sig} at alpha=0.05")
    return dict(meanA=a.mean(),stdA=a.std(ddof=1),meanB=b.mean(),stdB=b.std(ddof=1),
                diff=d.mean(),cohen_d=cohen,t=t,p_t=pt,p_wilcoxon=pw)


def main():
    blob=torch.load(CACHE)
    feats,y,sg,lt=blob["features"],blob["class"],blob["signer"],blob["light"]
    res={a:{"best":[],"last10":[],"probe":[]} for a in ["baseline","jed"]}
    all_preds={}

    for arm in ["baseline","jed"]:
        print(f"\n===== training arm: {arm} =====")
        for k in range(5):
            tr_idx=(sg!=k).nonzero(as_tuple=True)[0]; te_idx=(sg==k).nonzero(as_tuple=True)[0]
            b,l10,pr,P,Y=train_fold(arm,feats,y,sg,lt,tr_idx,te_idx,k)
            res[arm]["best"].append(b); res[arm]["last10"].append(l10); res[arm]["probe"].append(pr)
            all_preds[f"{arm}_fold{k+1}_pred"]=P; all_preds[f"{arm}_fold{k+1}_true"]=Y
            print(f"  S{k+1}: best {b:5.1f} | last10 {l10:5.1f} | sigProbe {pr:5.1f}")

    # ---- paper table ----
    print("\n"+"="*64)
    print("MATCHED COMPARISON (5-fold leave-one-signer-out)")
    print("="*64)
    print(f"{'fold':>5} | {'base_l10':>8} {'jed_l10':>7} | {'base_probe':>10} {'jed_probe':>9}")
    print("-"*64)
    for k in range(5):
        print(f"  S{k+1} | {res['baseline']['last10'][k]:8.1f} {res['jed']['last10'][k]:7.1f} |"
              f" {res['baseline']['probe'][k]:10.1f} {res['jed']['probe'][k]:9.1f}")
    print("-"*64)
    bl=np.array(res['baseline']['last10']); jl=np.array(res['jed']['last10'])
    bp=np.array(res['baseline']['probe']);  jp=np.array(res['jed']['probe'])
    print(f" MEAN | {bl.mean():8.1f} {jl.mean():7.1f} | {bp.mean():10.1f} {jp.mean():9.1f}")
    print(f"  STD | {bl.std(ddof=1):8.1f} {jl.std(ddof=1):7.1f} | {bp.std(ddof=1):10.1f} {jp.std(ddof=1):9.1f}")

    # ---- statistics ----
    print("\n"+"="*64); print("PAIRED SIGNIFICANCE TESTS"); print("="*64)
    s_acc=paired_report("ACCURACY (last-10, higher better)", jl, bl, True)
    s_prb=paired_report("SIGNER PROBE (lower=more invariant)", jp, bp, False, chance="25% (4-way)")

    # ---- save artifacts ----
    json.dump({"config":{"epochs":EPOCHS,"k_adv":K_ADV,"lambd_cap":LAMBD_CAP,"seed":SEED},
               "per_fold":res,
               "stats":{"accuracy":s_acc,"signer_probe":s_prb},
               "prior_from_scratch":14.50},
              open("results_consolidated.json","w"), indent=2, default=float)
    with open("results_table.csv","w",newline="") as fh:
        w=csv.writer(fh)
        w.writerow(["fold","base_best","base_last10","base_sigprobe","jed_best","jed_last10","jed_sigprobe"])
        for k in range(5):
            w.writerow([f"S{k+1}",res['baseline']['best'][k],res['baseline']['last10'][k],
                        res['baseline']['probe'][k],res['jed']['best'][k],
                        res['jed']['last10'][k],res['jed']['probe'][k]])
        w.writerow(["MEAN",np.mean(res['baseline']['best']),bl.mean(),bp.mean(),
                    np.mean(res['jed']['best']),jl.mean(),jp.mean()])
    np.savez("predictions_final.npz", **all_preds)

    print("\nSaved: results_consolidated.json | results_table.csv | predictions_final.npz")
    print("       checkpoints_final/{baseline,jed}_fold{1..5}.pt")


if __name__=="__main__":
    main()
