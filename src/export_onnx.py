"""Xuất ONNX sớm từ checkpoint hiện tại (không cần chấm điểm, không cần đạt KPI)."""
import shutil, sys
import numpy as np, torch
from safetensors.torch import save_file
from common import *

def main():
    sp = WORK / "state.pt"
    if not sp.exists():
        raise SystemExit("Chưa có checkpoint (state.pt). Hãy chạy Get Started hoặc Automatic Training trước.")
    state = torch.load(sp, map_location="cpu", weights_only=True)
    name = CFG["name"]
    teacher = load_teacher().cpu()
    student = make_student(teacher, state["keep"]); student.load_state_dict(state["ema"]); student.eval()

    out = WORK / "onnx_early"; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    onnx_path = out / f"4x-{name}.onnx"
    torch.onnx.export(student, torch.rand(1, 3, 64, 64), str(onnx_path), opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "H", 3: "W"}})

    # kiểm tra: ONNX phải ra cùng kết quả với PyTorch, kể cả với kích thước khác lúc xuất
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for h, w in ((64, 64), (48, 80)):
        x = torch.rand(1, 3, h, w)
        with torch.no_grad(): ref = student(x).numpy()
        got = sess.run(None, {"input": x.numpy()})[0]
        assert got.shape == ref.shape, f"sai kích thước đầu ra {got.shape} != {ref.shape}"
        worst = max(worst, float(np.abs(got - ref).max()))
    assert worst < 1e-2, f"ONNX lệch PyTorch quá nhiều: {worst}"

    sd = {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()}
    torch.save(sd, out / f"4x-{name}.pth"); save_file(sd, out / f"4x-{name}.safetensors")
    shutil.copy(ROOT / "MODEL_LICENSE.md", out)

    size = onnx_path.stat().st_size / 1e6
    params = sum(p.numel() for p in student.parameters())
    note = (f"BẢN ONNX SỚM (chưa chấm điểm, chưa xác nhận đạt KPI)\n"
            f"Model: {name} | RealPLKSR {state['keep']} block, 4x | {params:,d} tham số\n"
            f"Step: {state['step']} | Tổng thời gian train: {state['minutes']:.0f} phút\n"
            f"ONNX: {size:.1f} MB | lệch tối đa so với PyTorch: {worst:.2e}\n"
            f"Chỉ dùng phi thương mại (xem MODEL_LICENSE.md).\n")
    (out / "info.txt").write_text(note, encoding="utf-8")
    print(note)

if __name__ == "__main__":
    main()
