# extract_features.py — cache frozen DINOv2 per-frame features for all clips
import torch, timm, time
from torch.utils.data import DataLoader
from dataset import build_index, ISLWLVD

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
MODEL    = "vit_small_patch14_reg4_dinov2"   # 384-dim, frozen
NUM_SEG  = 16
OUT      = "features_dinov2_s14_reg4.pt"


@torch.no_grad()
def main():
    # 1. Frozen DINOv2 encoder
    print(f"Loading {MODEL} ...")
    enc = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=224).to(DEVICE)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    feat_dim = enc.num_features
    print(f"Encoder ready | feat_dim={feat_dim} | device={DEVICE}")

    # 2. Deterministic pass over every clip (train=False -> center crop, no flip)
    samples, c2i, s2i, l2i = build_index()
    ds = ISLWLVD(samples, num_segments=NUM_SEG, train=False)
    # batch=1 clip; flatten its T frames into the encoder in one shot
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)

    feats, ys, sgs, lts = [], [], [], []
    t0 = time.time()
    for n, (x, y, sg, lt) in enumerate(loader):
        # x: [1, T, 3, 224, 224] -> [T, 3, 224, 224]
        x = x.squeeze(0).to(DEVICE, non_blocking=True)
        f = enc(x)                      # [T, feat_dim]
        feats.append(f.cpu())
        ys.append(int(y)); sgs.append(int(sg)); lts.append(int(lt))
        if (n + 1) % 25 == 0:
            print(f"  {n+1:3d}/{len(ds)} clips  ({time.time()-t0:.1f}s)")

    features = torch.stack(feats)        # [N, T, feat_dim]
    torch.save({
        "features": features,            # [200, 16, 384]
        "class":   torch.tensor(ys),
        "signer":  torch.tensor(sgs),
        "light":   torch.tensor(lts),
        "class_to_idx": c2i,
        "model": MODEL, "num_segments": NUM_SEG, "feat_dim": feat_dim,
    }, OUT)

    print(f"\nSaved {OUT}")
    print(f"  features: {tuple(features.shape)}")
    print(f"  total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
