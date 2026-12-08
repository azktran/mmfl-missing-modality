"""Danh sách phương pháp và các "núm vặn" của từng cái (I3, I4, I10, I11).

Mỗi phương pháp chỉ là một tổ hợp tuỳ chọn trên CÙNG một simulator, nên khác biệt giữa các dòng
trong bảng kết quả chỉ đến từ đúng tuỳ chọn đó.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class MethodSpec:
    name: str
    adapters: bool = False          # có adapter dư cho từng modality không
    p_drop: float = 0.0             # modality dropout
    prox_mu: float = 0.0            # FedProx
    aggregate: str = "fedavg"       # fedavg | none (local) | central
    modality_aware: bool = False    # client không gửi adapter của modality nó không có
    force_modality: str | None = None   # "image" | "text": chỉ dùng một modality (Uni-*)
    ignore_missing: bool = False    # centralized: cận trên, mọi mẫu đủ modality
    prototypes: bool = False        # PmcmFL-style
    meta: bool = False              # Meta-Adapter (FOMAML trên adapter)
    txt_near_identity: bool = True  # khởi tạo adapter chữ gần-đồng-nhất
    reinit_at_t0: bool = False      # Retrain (RQ6)
    rq: str = ""


def _ad(p=0.3, **kw):
    return MethodSpec("adapter", adapters=True, p_drop=p, modality_aware=True, **kw)


METHODS = {
    # --- baseline (I3) ---
    "fedavg": MethodSpec("fedavg", rq="baseline"),
    "fedprox": MethodSpec("fedprox", prox_mu=0.01, rq="baseline"),
    "local": MethodSpec("local", aggregate="none", rq="baseline"),
    "centralized": MethodSpec("centralized", aggregate="central", ignore_missing=True, rq="baseline"),
    "uni_image": MethodSpec("uni_image", force_modality="image", rq="baseline"),
    "uni_text": MethodSpec("uni_text", force_modality="text", rq="baseline"),
    "pmcmfl": MethodSpec("pmcmfl", prototypes=True, rq="baseline"),
    # --- đề xuất (I4) + ablation RQ3 ---
    "adapter": replace(_ad(), rq="RQ1"),
    "adapter_p0.1": replace(_ad(0.1), name="adapter_p0.1", rq="tune"),
    "adapter_p0.5": replace(_ad(0.5), name="adapter_p0.5", rq="tune"),
    "adapter_nodrop": replace(_ad(0.0), name="adapter_nodrop", rq="RQ3"),
    "adapter_noadapter": MethodSpec("adapter_noadapter", p_drop=0.3, rq="RQ3"),
    # --- RQ7 (I11) ---
    "meta_adapter": replace(_ad(0.0), name="meta_adapter", meta=True, rq="RQ7"),
    # --- RQ6 (I10) ---
    "retrain": replace(_ad(), name="retrain", reinit_at_t0=True, rq="RQ6"),
    "naive": MethodSpec("naive", adapters=True, txt_near_identity=False, modality_aware=True, rq="RQ6"),
    "ad_extend": replace(_ad(), name="ad_extend", rq="RQ6"),
}


def get_method(name: str, cfg: dict | None = None) -> MethodSpec:
    if name not in METHODS:
        raise ValueError(f"Phương pháp lạ: {name}. Có: {sorted(METHODS)}")
    spec = METHODS[name]
    m = (cfg or {}).get("method", {})
    if spec.prox_mu and "fedprox_mu" in m:
        spec = replace(spec, prox_mu=float(m["fedprox_mu"]))
    if name in {"adapter", "adapter_noadapter", "ad_extend", "retrain"} and "p_drop" in m:
        spec = replace(spec, p_drop=float(m["p_drop"]))
    return spec
