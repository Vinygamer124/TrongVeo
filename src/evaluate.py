"""So sánh teacher vs student, tạo report.txt + ảnh, xuất ONNX/trọng số khi đạt ngưỡng."""
import json, os, random, subprocess, sys, time, shutil
import lpips, torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from common import *

def export_onnx(m, path):
    torch.onnx.export(m.cpu().eval(), torch.rand(1, 3, 64, 64), str(path), opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "H", 3: "W"}})
    m.to(DEV)

def bench(path, threads, tile):
    cmd = [sys.executable, str(ROOT / "src/bench.py"), str(path), str(threads), str(tile)]
    if shutil.which("taskset"):
        cpus = sorted(os.sched_getaffinity(0))[:threads]
        cmd = ["taskset", "-c", ",".join(map(str, cpus))] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return json.loads(r.stdout.splitlines()[-1]) if r.returncode == 0 else None

def main():
    E, P = CFG["eval"], CFG["promote"]
    out = WORK / "report"; shutil.rmtree(out, ignore_errors=True); (out / "images").mkdir(parents=True)
    state = torch.load(WORK / "state.pt", map_location="cpu", weights_only=True)
    teacher = load_teacher()
    student = make_student(teacher, state["keep"]); student.load_state_dict(state["ema"]); student.eval()
    models = {"goc": teacher, "student": student}
    perc = lpips.LPIPS(net="alex", verbose=False).to(DEV).eval()
    files = images(WORK / "data/val")[: E["max_images"]]
    res = {k: {"psnr": [], "lpips": [], "sharp": []} for k in models}
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        c = min(E["crop_hr"], im.width, im.height) // 4 * 4
        x, y = (im.width - c) // 2, (im.height - c) // 2
        hr_im = im.crop((x, y, x + c, y + c))
        lr_im = degrade(hr_im, random.Random(1000 + i))       # seed cố định: lần chạy nào cũng cùng đề thi
        hr, lr = to_t(hr_im)[None].to(DEV), to_t(lr_im)[None].to(DEV)
        outs = {}
        for k, m in models.items():
            with torch.no_grad():
                sr = m(lr).clamp(0, 1)
                sr = (sr * 255).round() / 255
                res[k]["psnr"].append(float(-10 * torch.log10(((sr - hr) ** 2).mean() + 1e-10)))
                res[k]["lpips"].append(float(perc(sr * 2 - 1, hr * 2 - 1)))
                res[k]["sharp"].append(sharpness(sr, hr))
            outs[k] = to_img(sr[0])
        if i < E["samples"]:
            row = [("0_dau_vao", lr_im.resize(hr_im.size, Image.NEAREST)), ("1_model_goc", outs["goc"]),
                   ("2_student", outs["student"]), ("3_anh_chuan", hr_im)]
            sheet = Image.new("RGB", (c * 4, c + 24), "white"); d = ImageDraw.Draw(sheet)
            for j, (name, img) in enumerate(row):
                img.save(out / "images" / f"mau{i+1}_{name}.png")
                sheet.paste(img, (j * c, 24)); d.text((j * c + 6, 6), name, fill="black")
            lr_im.save(out / "images" / f"mau{i+1}_dau_vao_kich_thuoc_that.png")
            sheet.save(out / "images" / f"mau{i+1}_so_sanh.png")
    avg = {k: {m: sum(v) / len(v) for m, v in d.items()} for k, d in res.items()}
    params = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}

    onnx = {k: WORK / f"{k}.onnx" for k in models}
    for k, m in models.items(): export_onnx(m, onnx[k])
    phone = []
    for label, th in (("may yeu (1 nhan)", 1), ("dien thoai tam trung (mo phong, 4 nhan)", 4)):
        th = min(th, len(os.sched_getaffinity(0)))
        for k in models:
            b = bench(onnx[k], th, 128)
            phone.append(f"  {label:42s} {k:8s} " + (f"{b['sec']*1000:8.0f} ms/tile128  RAM {b['ram_mb']:.0f} MB" if b else "LỖI (hết RAM/timeout)"))

    g, s = avg["goc"], avg["student"]
    checks = {
        "PSNR": s["psnr"] - g["psnr"] >= P["psnr_gain_db"],
        "LPIPS": s["lpips"] <= g["lpips"] * P["lpips_max_ratio"],
        "Do net": abs(s["sharp"] - 1) <= abs(g["sharp"] - 1) + P["sharp_tol"],
    }
    # phải tốt hơn cả bản chính thức lần trước thì mới phát hành bản mới
    bf = WORK / "best.json"
    best = json.loads(bf.read_text()) if bf.exists() else None
    promote = all(checks.values()) and (best is None or s["lpips"] < best["lpips"])
    name = CFG["name"]
    lines = [f"BÁO CÁO {name}  -  {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}",
             f"Tổng thời gian train: {state['minutes']:.0f} phút | step: {state['step']}",
             f"Teacher: {teacher_path().name} (Kim2091, CC BY-NC-SA 4.0)",
             f"Student: RealPLKSR {state['keep']} block, scale 4x",
             f"Số ảnh chấm điểm: {len(files)}", "",
             f"{'':10s}{'tham số':>12s}{'PSNR↑':>10s}{'LPIPS↓':>10s}{'Độ nét(1=chuẩn)':>17s}"]
    lines += [f"{k:10s}{params[k]:>12,d}{avg[k]['psnr']:>10.3f}{avg[k]['lpips']:>10.4f}{avg[k]['sharp']:>17.2f}" for k in models]
    lines += ["", "Hiệu năng (giả lập trên máy chủ, KHÔNG phải điện thoại thật):"] + phone
    lines += ["", "Tiêu chí: " + ", ".join(f"{k}={'ĐẠT' if v else 'CHƯA'}" for k, v in checks.items()),
              "KẾT LUẬN: " + ("XUẤT BẢN CHÍNH THỨC" if promote else "Chưa đủ tốt - chạy Automatic Training tiếp.")]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f: f.write(f"promoted={str(promote).lower()}\n")
    src_csv = WORK / "data/SOURCES.csv"
    if src_csv.exists(): shutil.copy(src_csv, out)

    rel = WORK / "release"; shutil.rmtree(rel, ignore_errors=True)
    if promote:
        rel.mkdir()
        sd = {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()}
        torch.save(sd, rel / f"4x-{name}.pth"); save_file(sd, rel / f"4x-{name}.safetensors")
        shutil.copy(onnx["student"], rel / f"4x-{name}.onnx")
        shutil.copy(out / "report.txt", rel); shutil.copy(ROOT / "MODEL_LICENSE.md", rel)
        if src_csv.exists(): shutil.copy(src_csv, rel)
        bf.write_text(json.dumps(s))

if __name__ == "__main__":
    main()
