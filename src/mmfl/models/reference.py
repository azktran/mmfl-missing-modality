"""Model tham chiếu dùng cho D5 (đo thời gian) và làm điểm xuất phát cho I2.

Kiến trúc giống thiết kế trong tài liệu: embedding CLIP đóng băng (đã tính sẵn) → adapter dư
x + MLP(x) (512→64→512) cho từng modality → nối [ảnh, chữ, mask] → fusion 256 → head.
I2 có thể thay đổi chi tiết; giữ nguyên giao diện forward(img, txt, mask).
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
    def __init__(self, num_classes=101, dim=512, bottleneck=64, hidden=256, use_adapters=True):
        super().__init__()
        self.img_adapter = ResidualAdapter(dim, bottleneck) if use_adapters else nn.Identity()
        self.txt_adapter = ResidualAdapter(dim, bottleneck) if use_adapters else nn.Identity()
        self.fusion = nn.Sequential(nn.Linear(2 * dim + 2, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, img, txt, mask):
        zi = self.img_adapter(img) * mask[:, :1]   # modality thiếu → 0 sau adapter
        zt = self.txt_adapter(txt) * mask[:, 1:]
        return self.head(self.fusion(torch.cat([zi, zt, mask], 1)))


def modality_dropout(mask: torch.Tensor, p: float, generator=None) -> torch.Tensor:
    """Ẩn ngẫu nhiên một modality với xác suất p, chỉ ở mẫu đang có đủ cả hai (không bao giờ ẩn cả hai)."""
    if p <= 0:
        return mask
    full = (mask.sum(1) == 2)
    drop = (torch.rand(len(mask), generator=generator) < p) & full
    which = torch.randint(0, 2, (len(mask),), generator=generator)
    out = mask.clone()
    out[drop, which[drop]] = 0
    return out


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
