"""Đưa / lấy embedding CLIP đã trích lên HuggingFace Hub (dataset), để cả nhóm dùng chung một bộ.

  # người đã trích embedding (cần token HF quyền write, đặt trong biến môi trường HF_TOKEN):
  python scripts/hf_feats.py upload feats --repo <tài-khoản>/mmfl-clip-feats --subdir food101
  # người khác:
  python scripts/hf_feats.py download feats --repo <tài-khoản>/mmfl-clip-feats --subdir food101
  python scripts/feats_manifest.py feats --check results/feats_food101.sha256
"""
import argparse
import os
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["upload", "download"])
    ap.add_argument("feats")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--subdir", required=True, help="food101 hoặc mmimdb")
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    if a.action == "upload":
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(a.repo, repo_type="dataset", exist_ok=True, private=True)
        api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.feats, path_in_repo=a.subdir,
                          allow_patterns=["*.npy", "*.json", "*.txt"])
        print("đã tải lên", f"https://huggingface.co/datasets/{a.repo}/tree/main/{a.subdir}")
    else:
        tmp = snapshot_download(a.repo, repo_type="dataset", allow_patterns=[f"{a.subdir}/*"], token=os.environ.get("HF_TOKEN"))
        out = Path(a.feats)
        out.mkdir(parents=True, exist_ok=True)
        for p in (Path(tmp) / a.subdir).iterdir():
            shutil.copy2(p, out / p.name)
        print("đã tải về", out)


if __name__ == "__main__":
    main()
