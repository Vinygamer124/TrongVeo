# TrongVeo-4x
Student upscaler 4x nhẹ hơn, tạo từ UltraSharp V2 Lite, mục tiêu giảm hạt rỗ. Đổi tên trong `config.yaml`.

## Cách dùng
1. Tạo repo GitHub và đẩy toàn bộ thư mục này lên (cả `.github/`).
2. Settings → Actions → General → Workflow permissions → **Read and write**.
3. Actions → **Get Started** → Run workflow (một lần).
4. Actions → **Automatic Training** → nhập số phút (5–300) và nhập số phiên nối tiếp tối đa (1–50); tự dừng khi đạt KPI. Chạy lại bất cứ lúc nào, nó train tiếp.

## Kết quả
- Artifact `report-*`: `report.txt`, 12 bộ ảnh (đầu vào, model gốc, student, ảnh chuẩn, ảnh ghép).
- Khi không thua model gốc ở PSNR, LPIPS và độ nét (`promote` trong config): Release `model-*` có `.pth`, `.safetensors`, `.onnx`.
- Release `training-state`: checkpoint. Xoá nó để làm lại từ đầu (bắt buộc nếu đổi `keep_blocks`).

## Thêm ảnh của bạn
Bỏ ảnh **sạch, nét, không nhiễu, bạn có quyền dùng** vào `data/custom/` (cạnh ≥ 256px).
Không dùng ảnh do AI upscale ra làm ảnh chuẩn, vì model sẽ học lại hạt rỗ.

## Giới hạn cần biết
- Runner miễn phí chỉ có CPU: mỗi phiên train được rất ít step, có thể cần nhiều phiên và chưa chắc đạt ngưỡng.
  Muốn kết quả nhanh và mạnh hơn: dùng self-hosted runner có GPU NVIDIA.
- Repo private bị giới hạn phút Actions hằng tháng. Đọc điều khoản Actions của GitHub trước khi chạy dày đặc.
- Chấm điểm "điện thoại" là giả lập trên CPU máy chủ.
- Chỉ dùng phi thương mại (xem `MODEL_LICENSE.md`, `PERMISSION_REQUEST.md`).
