# model_jed.py — JEDNet: multi-point adversaries for strong-adversary disentanglement
import torch
import torch.nn as nn
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return g.neg() * ctx.lambd, None

def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


def _adv_head(d_in, n_out):
    # deep, unregularized -> strong adversary
    return nn.Sequential(
        nn.Linear(d_in, d_in), nn.ReLU(),
        nn.Linear(d_in, d_in), nn.ReLU(),
        nn.Linear(d_in, n_out))


class ASDNet(nn.Module):
    def __init__(self, feat_dim=384, num_classes=20, num_signers=5,
                 num_lights=2, num_segments=16, d_model=256,
                 nhead=4, nlayers=2, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(feat_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, num_segments + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2,
                                         dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, nlayers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(d_model, num_classes)
        self.adv = nn.ModuleDict({
            "e_s": _adv_head(d_model, num_signers),   # early signer
            "e_l": _adv_head(d_model, num_lights),    # early lighting
            "l_s": _adv_head(d_model, num_signers),   # late signer
            "l_l": _adv_head(d_model, num_lights),    # late lighting
        })

    def backbone(self, x):
        h = self.proj(x)                      # [B,T,d]
        early = h.mean(dim=1)                 # [B,d] pre-temporal
        B = x.size(0)
        cls = self.cls_token.expand(B, -1, -1)
        z = torch.cat([cls, h], dim=1) + self.pos
        z = self.encoder(z)
        late = self.norm(z[:, 0])             # [B,d] CLS
        return early, late

    def classify(self, late):
        return self.cls_head(self.drop(late))

    def adv_forward(self, early, late):
        return (self.adv["e_s"](early), self.adv["e_l"](early),
                self.adv["l_s"](late),  self.adv["l_l"](late))

    def extractor_params(self):
        adv_ids = {id(p) for p in self.adv.parameters()}
        return [p for p in self.parameters() if id(p) not in adv_ids]

    def adv_params(self):
        return list(self.adv.parameters())

    def reinit_adv(self):
        for m in self.adv.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


JEDNet = ASDNet   # backward-compat alias for older training scripts


if __name__ == "__main__":
    m = ASDNet()
    ext = sum(p.numel() for p in m.extractor_params())
    adv = sum(p.numel() for p in m.adv_params())
    x = torch.randn(4, 16, 384)
    e, l = m.backbone(x)
    print(f"ASD-Net | extractor params: {ext:,} | adversary params: {adv:,}")
    print(f"early {tuple(e.shape)}  late {tuple(l.shape)}  class {tuple(m.classify(l).shape)}")
