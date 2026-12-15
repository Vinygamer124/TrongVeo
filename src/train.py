import argparse, copy, random, time
import lpips, torch, torch.nn.functional as F
from PIL import Image
from common import *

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
                x, y = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
                hr = im.crop((x, y, x + s, y + s))
                if rng.random() < 0.5: hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
                if rng.random() < 0.5: hr = hr.transpose(Image.ROTATE_90)
                yield to_t(degrade(hr, rng)), to_t(hr)

def loss_fn(out, hr, teacher_out, w, percep):
    l = F.l1_loss(out, hr)
    l += 0.5 * (F.l1_loss(out.diff(dim=-1), hr.diff(dim=-1)) + F.l1_loss(out.diff(dim=-2), hr.diff(dim=-2)))
    hp = lambda x: (x - blur(x)).abs()
    l += 0.5 * (F.relu(hp(out) - hp(hr)) * flat_mask(hr)).mean()      # chỉ phạt hạt THỪA ở vùng phẳng
    l += 0.2 * percep(out * 2 - 1, hr * 2 - 1).mean()                 # ép giữ kết cấu, chống mịn bệt
    if teacher_out is not None:            # chỉ học cấu trúc tần số thấp của teacher
        l += w * F.l1_loss(blur(out), blur(teacher_out))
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
    opt = torch.optim.AdamW(net.parameters(), lr=T["lr"] if gpu else T["lr"] / 2, betas=(0.9, 0.99))
    step, total = 0, 0.0
    if state:
        net.load_state_dict(state["net"]); ema.load_state_dict(state["ema"]); opt.load_state_dict(state["opt"])
        step, total = state["step"], state["minutes"]
    files = images(WORK / "data/train")
    dl = iter(torch.utils.data.DataLoader(Patches(files, T["patch_lr"]),
              batch_size=T["batch_gpu"] if gpu else T["batch_cpu"], num_workers=2))
    percep = lpips.LPIPS(net="vgg", verbose=False).to(DEV).eval().requires_grad_(False)
    start = last = time.time()

    def checkpoint():
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "keep": keep,
                    "step": step, "minutes": total + (time.time() - start) / 60}, sp.with_suffix(".tmp"))
        sp.with_suffix(".tmp").replace(sp)

    while time.time() - start < a.minutes * 60:
        lr, hr = (t.to(DEV) for t in next(dl))
        t_out = None
        if gpu or step % T["distill_every_cpu"] == 0:
            with torch.no_grad(): t_out = teacher(lr).clamp(0, 1)
        loss = loss_fn(net(lr), hr, t_out, T["distill_weight"], percep)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
        d = min(T["ema"], step / (step + 10))
        with torch.no_grad():
            for e, p in zip(ema.parameters(), net.parameters()): e.lerp_(p, 1 - d)
        if step % 20 == 0: print(f"step {step} loss {loss.item():.4f}", flush=True)
        if time.time() - last > T["save_every_min"] * 60: checkpoint(); last = time.time()
    checkpoint(); print("Xong. Tổng step:", step)
