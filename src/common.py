import copy, random, io
from pathlib import Path
import numpy as np, torch, yaml
import torch.nn.functional as F
from PIL import Image, ImageFilter
from spandrel import ModelLoader

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
WORK = ROOT / "work"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EXT = {".png", ".jpg", ".jpeg", ".webp"}

def images(d):
    return sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in EXT)

def teacher_path():
    f = sorted((WORK / "teacher").glob("*.pth")) + sorted((WORK / "teacher").glob("*.safetensors"))
    if not f: raise SystemExit("Chưa có teacher. Hãy chạy Get Started.")
    return f[0]

def load_teacher():
    d = ModelLoader().load_from_file(str(teacher_path()))
    assert d.scale == CFG["scale"], "teacher không phải 4x"
    return d.model.eval().to(DEV)

def block_ids(m):
    return [i for i, b in enumerate(m.feats) if "Block" in type(b).__name__]

def make_student(teacher, keep):
    """Bỏ bớt các residual block cách đều nhau; phần còn lại giữ nguyên trọng số."""
    s = copy.deepcopy(teacher)
    ids = block_ids(s)
    assert ids, "teacher không phải kiến trúc RealPLKSR"
    keep = min(keep, len(ids))
    chosen = {ids[int(i)] for i in np.linspace(0, len(ids) - 1, keep).round()}
    s.feats = torch.nn.Sequential(*[b for i, b in enumerate(s.feats) if i not in ids or i in chosen])
    return s

def to_t(img):
    return torch.from_numpy(np.array(img.convert("RGB"), np.float32) / 255).permute(2, 0, 1)

def to_img(t):
    return Image.fromarray((t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))

def degrade(hr, rng):
    """Ảnh sạch -> ảnh đầu vào xấu: mờ, thu nhỏ, nhiễu, JPEG/WebP."""
    w, h = hr.width // 4, hr.height // 4
    x = hr
    if rng.random() < 0.3: x = x.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    x = x.resize((w, h), rng.choice([Image.BICUBIC, Image.BILINEAR, Image.LANCZOS, Image.BOX]))
    if rng.random() < 0.2:
        a = np.array(x, np.float32)
        n = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(1, 4), a.shape)
        x = Image.fromarray(np.clip(a + n, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        b = io.BytesIO()
        x.save(b, rng.choice(["JPEG", "JPEG", "WEBP"]), quality=rng.randint(65, 95))
        x = Image.open(b).convert("RGB")
    return x

def blur(x, k=5):
    return F.avg_pool2d(F.pad(x, [k // 2] * 4, mode="reflect"), k, 1)

def flat_mask(hr):
    """1 tại vùng phẳng của ảnh gốc (da, trời, tường) - nơi hạt rỗ lộ rõ nhất."""
    hp = (hr - blur(hr)).abs().mean(1, keepdim=True)
    return (blur(hp, 9) < 0.006).float()

def sharpness(sr, hr):
    """Lượng chi tiết so với ảnh chuẩn: 1.0 là bằng, thấp hơn là mịn/mờ."""
    hp = lambda x: (x - blur(x)).abs().mean()
    return float(hp(sr) / hp(hr).clamp(min=1e-6))

def grain(sr, hr):
    """Năng lượng tần số cao THỪA trong vùng phẳng (thấp = ít rỗ)."""
    m = flat_mask(hr)
    hp = lambda x: (x - blur(x)).abs().mean(1, keepdim=True)
    return float((F.relu(hp(sr) - hp(hr)) * m).sum() / m.sum().clamp(min=1))


def make_lpips(net="vgg"):
    """Tạo LPIPS tương thích PyTorch >= 2.6.
    lpips lưu trọng số linear (đi kèm trong gói pip) bằng định dạng cũ, trong khi
    torch.load mặc định weights_only=True từ 2.6 nên bị lỗi UnpicklingError.
    File này là trọng số gốc của chính gói lpips (đáng tin) nên chỉ nới lỏng cục bộ."""
    import torch, lpips
    orig = torch.load
    def _load(*a, **k):
        k["weights_only"] = False
        return orig(*a, **k)
    torch.load = _load
    try:
        return lpips.LPIPS(net=net, verbose=False)
    finally:
        torch.load = orig
