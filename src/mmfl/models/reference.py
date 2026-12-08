"""Mô hình dùng chung cho mọi phương pháp (I2).

Embedding CLIP đóng băng (tính sẵn) → [adapter dư x + MLP(x) cho từng modality] → nối [ảnh, chữ, mask]
→ fusion 256 → head. Modality thiếu bị nhân 0 SAU adapter (zero-filling) và bit mask báo cho fusion biết.
Giao diện cố định: logits = model(img, txt, mask).
"""

import torch
from torch import nn


class ResidualAdapter(nn.Module):
    def __init__(self, dim=512, bottleneck=64, near_identity=True):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        if near_identity:  # adapter mới gần như "không làm gì" → không phá model khi thêm modality (RQ6)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(torch.relu(self.down(x)))


class AdapterFusion(nn.Module):
    def __init__(self, num_classes=101, dim=512, bottleneck=64, hidden=256, use_adapters=True,
                 txt_near_identity=True):
        super().__init__()
        self.use_adapters = use_adapters
        if use_adapters:
            self.img_adapter = ResidualAdapter(dim, bottleneck)
            self.txt_adapter = ResidualAdapter(dim, bottleneck, near_identity=txt_near_identity)
        else:
            self.img_adapter = nn.Identity()
            self.txt_adapter = nn.Identity()
        self.fusion = nn.Sequential(nn.Linear(2 * dim + 2, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, img, txt, mask):
        zi = self.img_adapter(img) * mask[:, :1]
        zt = self.txt_adapter(txt) * mask[:, 1:]
        return self.head(self.fusion(torch.cat([zi, zt, mask], 1)))


class PrototypeCompletion(nn.Module):
    """Baseline kiểu PmcmFL (rút gọn): modality thiếu được thay bằng prototype lớp của modality đó.

    Lúc chấm (không biết nhãn): chữ thiếu = Σ_k softmax(sim(ảnh, proto_ảnh_k)/τ) · proto_chữ_k (và ngược lại).
    Lúc train (biết nhãn) dùng thẳng prototype của lớp đúng — xem simulator.
    """

    def __init__(self, base: AdapterFusion, num_classes, dim=512, tau=0.05):
        super().__init__()
        self.base = base
        self.tau = tau
        self.register_buffer("p_img", torch.zeros(num_classes, dim))
        self.register_buffer("p_txt", torch.zeros(num_classes, dim))

    def complete(self, img, txt, mask):
        has_i, has_t = mask[:, :1], mask[:, 1:]
        w_from_img = torch.softmax(img @ self.p_img.T / self.tau, 1)
        w_from_txt = torch.softmax(txt @ self.p_txt.T / self.tau, 1)
        txt_hat = w_from_img @ self.p_txt
        img_hat = w_from_txt @ self.p_img
        txt = has_t * txt + (1 - has_t) * has_i * txt_hat
        img = has_i * img + (1 - has_i) * has_t * img_hat
        filled = torch.clamp(mask + mask.flip(1), max=1.0)  # có ít nhất 1 modality → coi như đủ
        return img, txt, filled

    def forward(self, img, txt, mask):
        return self.base(*self.complete(img, txt, mask))


def modality_dropout(mask: torch.Tensor, p: float, generator=None) -> torch.Tensor:
    """Ẩn ngẫu nhiên một modality với xác suất p, chỉ ở mẫu đang có đủ cả hai (không bao giờ ẩn cả hai)."""
    if p <= 0:
        return mask
    full = mask.sum(1) == 2
    drop = (torch.rand(len(mask), generator=generator, device="cpu") < p).to(mask.device) & full
    which = torch.randint(0, 2, (len(mask),), generator=generator, device="cpu").to(mask.device)
    out = mask.clone()
    out[drop, which[drop]] = 0
    return out


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
