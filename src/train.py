import argparse, copy, random, time
import numpy as np
import lpips, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from common import *

def detail(im):
    """Lượng chi tiết nhỏ (lá, gạch, mặt người ở xa...) của một mảnh ảnh."""
    g = np.asarray(im.convert("L"), np.float32)
    return np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()

class Patches(torch.utils.data.IterableDataset):
    def __init__(self, files, lr): self.files, self.size = files, lr * 4
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(time.time_ns() + (info.id if info else 0))
        while True:
            im = Image.open(rng.choice(self.files)).convert("RGB")
            s = self.size
            if min(im.size) < s: continue
            for _ in range(8):
                def cut():
                    x, y = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
                    return im.crop((x, y, x + s, y + s))
                hr = cut()
                if rng.random() < CFG["train"]["detail_ratio"]:     # chọn mảnh nhiều chi tiết nhất trong 4
                    hr = max([hr, cut(), cut(), cut()], key=detail)
                if rng.random() < 0.5: hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
                if rng.random() < 0.5: hr = hr.transpose(Image.ROTATE_90)
                yield to_t(degrade(hr, rng)), to_t(hr)

class Disc(nn.Module):
    """Bộ phân biệt nhỏ theo từng mảng ảnh: dạy student sinh kết cấu giống ảnh thật, không bệt, không sơn dầu."""
    def __init__(self, ch=32):
        super().__init__()
        sn = nn.utils.spectral_norm
        L, c = [sn(nn.Conv2d(3, ch, 3, 1, 1)), nn.LeakyReLU(0.2, True)], ch
        for o in (ch * 2, ch * 4, ch * 4):
            L += [sn(nn.Conv2d(c, o, 4, 2, 1)), nn.LeakyReLU(0.2, True), sn(nn.Conv2d(o, o, 3, 1, 1)), nn.LeakyReLU(0.2, True)]
            c = o
        L += [sn(nn.Conv2d(c, 1, 3, 1, 1))]
        self.net = nn.Sequential(*L)
    def forward(self, x): return self.net(x * 2 - 1)

def hf(x): return x - blur(x)

def loss_fn(out, hr, teacher_out, T, percep, disc, gw):
    l = F.l1_loss(out, hr)
    l += 0.5 * (F.l1_loss(out.diff(dim=-1), hr.diff(dim=-1)) + F.l1_loss(out.diff(dim=-2), hr.diff(dim=-2)))
    l += T["hf_weight"] * F.l1_loss(hf(out), hf(hr))                       # kéo chi tiết thật của ảnh chuẩn về
    l += T["flat_weight"] * (F.relu(hf(out).abs() - hf(hr).abs()) * flat_mask(hr)).mean()  # chỉ chặn hạt thừa ở vùng phẳng (nhẹ)
    c = 128; i = random.randint(0, out.shape[-1] - c); j = random.randint(0, out.shape[-2] - c)
    l += T["lpips_weight"] * percep(out[..., j:j+c, i:i+c] * 2 - 1, hr[..., j:j+c, i:i+c] * 2 - 1).mean()
    if teacher_out is not None:        # teacher chỉ dạy bố cục/màu (tần số thấp), KHÔNG dạy kết cấu "sơn dầu"
        l += T["distill_weight"] * F.l1_loss(blur(out), blur(teacher_out))
    if gw > 0: l += gw * F.softplus(-disc(out)).mean()
    return l

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=60); a = ap.parse_args()
    T, gpu = CFG["train"], DEV == "cuda"
    torch.manual_seed(int(time.time()))
    teacher = load_teacher().requires_grad_(False)
    sp = WORK / "state.pt"
    state = torch.load(sp, map_location="cpu", weights_only=True) if sp.exists() else None
    keep = state["keep"] if state else CFG["model"]["keep_blocks"]
    net = make_student(teacher, keep).requires_grad_(True).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    disc = Disc().to(DEV).train()
    lr0 = T["lr"] if gpu else T["lr"] / 2
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, betas=(0.9, 0.99))
    dopt = torch.optim.AdamW(disc.parameters(), lr=lr0 / 2, betas=(0.5, 0.99))
    step, total, gstep = 0, 0.0, 0
    if state:
        net.load_state_dict(state["net"]); ema.load_state_dict(state["ema"]); opt.load_state_dict(state["opt"])
        step, total, gstep = state["step"], state["minutes"], state.get("gstep", 0)
        if "disc" in state: disc.load_state_dict(state["disc"]); dopt.load_state_dict(state["dopt"])
    files = images(WORK / "data/train")
    dl = iter(torch.utils.data.DataLoader(Patches(files, T["patch_lr"]),
              batch_size=T["batch_gpu"] if gpu else T["batch_cpu"], num_workers=2))
    percep = lpips.LPIPS(net="vgg", verbose=False).to(DEV).eval().requires_grad_(False)
    start = last = time.time()

    def checkpoint():
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "keep": keep,
                    "disc": disc.state_dict(), "dopt": dopt.state_dict(), "gstep": gstep,
                    "step": step, "minutes": total + (time.time() - start) / 60}, sp.with_suffix(".tmp"))
        sp.with_suffix(".tmp").replace(sp)

    while time.time() - start < a.minutes * 60:
        lr, hr = (t.to(DEV) for t in next(dl))
        t_out = None
        if gpu or step % T["distill_every_cpu"] == 0:
            with torch.no_grad(): t_out = teacher(lr).clamp(0, 1)
        gw = T["gan_weight"] * min(1.0, gstep / T["gan_ramp"]) if T["gan_weight"] > 0 else 0.0
        out = net(lr)
        if gw > 0:                                     # cập nhật bộ phân biệt
            d = F.softplus(-disc(hr)).mean() + F.softplus(disc(out.detach())).mean()
            dopt.zero_grad(); d.backward(); dopt.step()
        loss = loss_fn(out, hr, t_out, T, percep, disc, gw)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1; gstep += 1
        dec = min(T["ema"], step / (step + 10))
        with torch.no_grad():
            for e, p in zip(ema.parameters(), net.parameters()): e.lerp_(p, 1 - dec)
        if step % 20 == 0: print(f"step {step} loss {loss.item():.4f} gan_w {gw:.4f}", flush=True)
        if time.time() - last > T["save_every_min"] * 60: checkpoint(); last = time.time()
    checkpoint(); print("Xong. Tổng step:", step)
