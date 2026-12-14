"""Tải UltraSharp V2 Lite từ Hugging Face của tác giả."""
import shutil
from huggingface_hub import hf_hub_download, list_repo_files
from common import CFG, WORK

out = WORK / "teacher"; out.mkdir(parents=True, exist_ok=True)
if not (any(out.glob("*.pth")) or any(out.glob("*.safetensors"))):
    repo, key = CFG["teacher"]["repo"], CFG["teacher"]["match"]
    files = [f for f in list_repo_files(repo) if key in f.lower() and f.endswith((".safetensors", ".pth"))]
    if not files: raise SystemExit(f"Không tìm thấy file '{key}' trong {repo}. Đặt file vào work/teacher/ thủ công.")
    f = sorted(files, key=lambda n: not n.endswith(".safetensors"))[0]
    shutil.copy(hf_hub_download(repo, f), out / f.split("/")[-1])
    print("Đã tải", f)
