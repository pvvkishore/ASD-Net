# model.py — temporal head over frozen DINOv2 features, with optional JED (dual GRL)
import torch
import torch.nn as nn
from torch.autograd import Function


# ── Gradient Reversal Layer ─────────────────────────────────────────
class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


# ── Temporal head ───────────────────────────────────────────────────
class TemporalHead(nn.Module):
    def __init__(self, feat_dim=384, num_classes=20, num_signers=5,
                 num_lights=2, num_segments=16, d_model=256,
                 nhead=4, nlayers=2, dropout=0.3, use_jed=True):
        super().__init__()
        self.use_jed = use_jed

        self.proj = nn.Linear(feat_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, num_segments + 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # Task head
        self.cls_head = nn.Linear(d_model, num_classes)
        # Adversarial heads (used only if use_jed)
        self.signer_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Linear(d_model // 2, num_signers))
        self.light_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Linear(d_model // 2, num_lights))

    def forward(self, x, lambd=0.0):
        # x: [B, T, feat_dim]
        B = x.size(0)
        h = self.proj(x)                                  # [B, T, d]
        cls = self.cls_token.expand(B, -1, -1)            # [B, 1, d]
        h = torch.cat([cls, h], dim=1) + self.pos         # [B, T+1, d]
        h = self.encoder(h)
        pooled = self.drop(self.norm(h[:, 0]))            # [B, d] (CLS)

        logits = self.cls_head(pooled)
        if not self.use_jed:
            return logits, None, None

        rev = grad_reverse(pooled, lambd)
        return logits, self.signer_head(rev), self.light_head(rev)


# ── Self-test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    m = TemporalHead(use_jed=True)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    x = torch.randn(4, 16, 384)
    logits, sg, lt = m(x, lambd=1.0)
    print(f"Trainable params : {n_params:,}")
    print(f"class logits : {tuple(logits.shape)}")
    print(f"signer logits: {tuple(sg.shape)}")
    print(f"light logits : {tuple(lt.shape)}")

    m2 = TemporalHead(use_jed=False)
    logits2, a, b = m2(x)
    print(f"[use_jed=False] class: {tuple(logits2.shape)} | signer={a} light={b}")
