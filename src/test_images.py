"""Chạy thử ảnh trong test_input/ qua model gốc và model đang huấn luyện, giữ nguyên chất lượng (4x)."""
import os, shutil, sys, time
import numpy as np, torch
from PIL import Image, ImageOps
from common import *

TILE, PAD = 256, 32          # chia ô để không hết RAM; PAD là phần chồng lấn chống lộ đường nối
IN, OUT = ROOT / "test_input", WORK / "test_output"
TYPES = EXT | {".bmp", ".tif", ".tiff"}

def load_rgb(f):
    im = ImageOps.exif_transpose(Image.open(f))            # xoay đúng chiều ảnh chụp điện thoại
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)   # nền trong suốt -> trắng
    return im.convert("RGB")

@torch.inference_mode()
def upscale(model, im, s, tick=lambda i, n: None):
    a = np.array(im)
    h, w = a.shape[:2]
    out = np.empty((h * s, w * s, 3), np.uint8)
    n, i = len(range(0, h, TILE)) * len(range(0, w, TILE)), 0
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            y0, x0 = max(y - PAD, 0), max(x - PAD, 0)
            y1, x1 = min(y + TILE + PAD, h), min(x + TILE + PAD, w)
            t = torch.from_numpy(a[y0:y1, x0:x1].astype(np.float32) / 255).permute(2, 0, 1)[None].to(DEV)
            r = (model(t)[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            th, tw = min(TILE, h - y) * s, min(TILE, w - x) * s
            oy, ox = (y - y0) * s, (x - x0) * s
            out[y * s:y * s + th, x * s:x * s + tw] = r[oy:oy + th, ox:ox + tw]
            i += 1; tick(i, n)
    return Image.fromarray(out)

class Progress:
    """In phần trăm, ô đang xử lý và thời gian còn lại ra log (tối đa 5 giây một dòng)."""
    def __init__(self, total):
        self.total, self.done, self.start, self.last = max(total, 1), 0, time.time(), 0.0
    def tick(self, label, i, n):
        self.done += 1
        now = time.time()
        if i < n and now - self.last < 5: return
        self.last = now
        pct = min(self.done / self.total, 1.0)
        eta = (now - self.start) / self.done * max(self.total - self.done, 0)
        bar = "#" * int(pct * 20) + "-" * (20 - int(pct * 20))
        print(f"[{bar}] {pct:4.0%} | {label} | ô {i}/{n} | còn ~{int(eta // 60)}p{int(eta % 60):02d}s", flush=True)

def count_tiles(f):
    try:
        w, h = load_rgb(f).size
        return len(range(0, h, TILE)) * len(range(0, w, TILE))
    except Exception: return 0

def main():
    files = sorted(p for p in IN.rglob("*") if p.is_file() and p.suffix.lower() in TYPES)
    skipped = sorted(p.name for p in IN.rglob("*") if p.is_file() and p.suffix.lower() not in TYPES and p.name != ".gitkeep")
    shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
    if not files:
        print("Không có ảnh trong test_input/. Định dạng hỗ trợ:", ", ".join(sorted(TYPES)))
        if skipped: sys.exit("File không hỗ trợ: " + ", ".join(skipped))
        return
    sp = WORK / "state.pt"
    if not sp.exists(): sys.exit("Chưa có checkpoint. Hãy chạy Get Started trước.")
    state = torch.load(sp, map_location="cpu", weights_only=True)
    teacher = load_teacher()
    student = make_student(teacher, state["keep"]); student.load_state_dict(state["ema"]); student.eval()
    s = CFG["scale"]
    lines = [f"Model gốc: {teacher_path().name}",
             f"Model đang train: {state['keep']} block, step {state['step']}, {state['minutes']:.0f} phút", ""]
    failed = [f"{n}: định dạng không hỗ trợ" for n in skipped]
    bar = Progress(sum(count_tiles(f) for f in files) * 2)      # x2 vì có 2 model
    for i, f in enumerate(files, 1):
        d = OUT / f"{i:02d}_{f.stem}"
        try:
            im = load_rgb(f); d.mkdir()
            shutil.copy(f, d / f"1_anh_goc{f.suffix.lower()}")     # giữ nguyên file bạn upload
            size = f"{im.width * s}x{im.height * s}"
            times = []
            for name, m in (("2_model_goc", teacher), ("3_model_dang_train", student)):
                t0 = time.time()
                label = f"ảnh {i}/{len(files)} {f.name} {name[2:]}"
                out = upscale(m, im, s, lambda k, n: bar.tick(label, k, n))
                print(f"Đang lưu PNG {size}...", flush=True)
                out.save(d / f"{name}_{size}.png", compress_level=3)
                times.append(time.time() - t0)
                print(f"[{i}/{len(files)}] {f.name} {name}: {times[-1]:.0f}s", flush=True)
            lines.append(f"{f.name}: {im.width}x{im.height} -> {size} | gốc {times[0]:.0f}s, đang train {times[1]:.0f}s")
        except Exception as e:
            shutil.rmtree(d, ignore_errors=True)
            failed.append(f"{f.name}: {e}")
    if failed: lines += ["", "LỖI:"] + failed
    text = "\n".join(lines) + "\n"
    (OUT / "info.txt").write_text(text, encoding="utf-8"); print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as g: g.write(f"```\n{text}```\n")
    if len(failed) - len(skipped) == len(files): sys.exit("Tất cả ảnh đều lỗi.")

if __name__ == "__main__":
    main()
