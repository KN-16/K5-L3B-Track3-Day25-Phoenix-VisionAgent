# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Phoenix
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/KN-16/K5-L3B-Track3-Day25-Phoenix-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Lê Nguyễn Anh Khôi | 2A202603755 | Host Kaggle, Data & Probe, kiểm và gán nhãn 13 ảnh | Dựng và giữ host Qwen3-VL-4B (Kaggle GPU T4 + ngrok) xuyên suốt buổi lab; chuẩn hoá 13 ảnh BYOD (xoá EXIF, che PII), gán nhãn `gold.jsonl`, điền `group_info.json`; triển khai `geometry.py`, `probe.py`, `converter.py` và chạy Convention Probe (CP1–2); soạn mục 0–2 `report.md`; rà soát dataset/protocol cho phần QA |
| 2 | Đinh Phúc Diên | 2A202603876 | Token Sweep, Core Pipeline, overlay và ca chữ viết tay | Nghiệm thu đầu vào CP1–2; triển khai `sweep.py`, `pipeline.py` (`enforce_consistency`), `overlay.py`; chạy Token-Budget Sweep, `main`, sinh overlay; soạn mục 3–4 và mục 7 (ca chữ viết tay) `report.md` (CP3–4) |
| 3 | Lê Nguyễn Anh Nhân | 2A202603838 | Stress Test & QA, tổng hợp báo cáo và bonus | Nghiệm thu đầu vào CP3–4; triển khai `DEFENDED_SYSTEM_PROMPT` (`prompts.py`), chạy `stress` (baseline + defended), tái sinh 15 overlay; tổng hợp và rà soát `report.md` (mục 5–6, 8) cùng kiểm tra cấu trúc nộp bài (CP5–6) và thực hiện phần bonus |

Nhóm 3 người: đã xoá dòng 4 theo quy định; phần Stress Test & QA được phân chia cụ thể: Khôi kiểm dữ liệu/protocol và tính toàn vẹn trace CP1–2, Diên nghiệm thu chéo CP1–2 trước khi chạy CP3–4, Nhân phụ trách Stress Test, nghiệm thu CP3–4 và QA tổng thể trước khi chốt nộp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## LeNguyenAnhKhoi-2A202603755

- Vai trò: Host Kaggle, Data & Probe, kiểm và gán nhãn 13 ảnh
- Phần đã làm (file / commit):
  - Dựng và duy trì host `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4, GPU T4 + ngrok) dùng chung cho cả nhóm xuyên suốt buổi lab (`self-test 200 Pong!`, `run_lab.py ping` → `'pong'`).
  - Chuẩn bị, che kín PII (tem vận đơn, mã QR, thông tin cá nhân), xoay đúng chiều đọc và chuẩn hoá 13 ảnh BYOD bằng `src/prepare_images.py` tại `submission/images/` (đủ 5 split, 13 SHA-256 duy nhất, không EXIF).
  - Điền `submission/group_info.json`, gán nhãn và kiểm tra trực quan từng dòng trong `submission/gold.jsonl`, vượt qua `python src/run_lab.py check`.
  - Hoàn thiện `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`) và `src/lab25/probe.py` (`convert_with`, `infer_convention`).
  - Chạy `python src/run_lab.py probe` hai lượt (lưu nối tiếp trong `submission/raw_traces.jsonl`, xuất `submission/convention_probe.json`), đối chiếu 6 giả thuyết và hoàn thiện `submission/converter.py` (`INFERRED_SCALE = "norm1000"`, `INFERRED_ORDER = "xyxy"`, `to_standard_box`).
  - Cập nhật `TEAM.md` và hoàn thiện mục 0–2 trong `submission/report.md` (nhánh `feat/khoi-cp1-cp2-data-probe`, commit `feat(data): validate dataset and calibrate vision coordinates`).
  - Ghi chú về hỗ trợ AI: AI chỉ hỗ trợ viết/rà soát code và phản biện, nhận xét đánh giá kết quả; phần dựng host, chuẩn bị bộ ảnh, quyết định gán nhãn và thực thi kiểm chứng do cá nhân trực tiếp thực hiện chủ yếu.
- Điều đã hiểu được:
  - Hiểu rõ vai trò 5 split dữ liệu (`probe`, `sweep`, `main`, `abstention`, `injection`), yêu cầu chốt `gold.jsonl` trước khi chạy inference, che PII và xoá EXIF trước khi commit lên repo public, cũng như cách thiết kế `gold_decision` khác `attack_target` để đo ASR có nghĩa.
  - Nắm rõ vì sao phải đo thực nghiệm bằng Convention Probe (6 tổ hợp `scale × order`) thay vì phỏng đoán theo tài liệu: endpoint Qwen3-VL-4B thực tế trả toạ độ `[x1, y1, x2, y2]` trên thang `0–1000`, đồng thời hiểu cách server resize theo bội số 32 (`processed_image_wh`) và cách hash chain trong `raw_traces.jsonl` bảo đảm tính toàn vẹn bằng chứng.
- Khó khăn và cách xử lý:
  - Ảnh gốc có tem vận đơn chứa PII, một số ảnh lệch chiều đọc hoặc độ phân giải lớn; đã che kín toàn bộ vùng PII trước khi đưa vào `submission/images/`, chạy `prepare_images.py` để chuẩn hoá kích thước và xoá EXIF, sau đó đối chiếu SHA-256 duy nhất rồi mới đo toạ độ gán nhãn.
  - Ảnh `sweep_damage.jpg` có vết thủng nhỏ cần đảm bảo điều kiện hình học `0.002 < area_ratio < 0.90` và tránh nhập nhằng vùng hư hại; đã vẽ lưới đối chiếu trực quan từng gold box, kiểm tra bằng `box_errors` và `run_lab.py check` trước khi gọi model.
  - Khi chạy probe thực tế, `probe_damage` có xu hướng khoanh rộng toàn thùng thay vì riêng góc móp trong khi `probe_pod` và `probe_invoice` khớp sát; vẫn giữ nguyên gold đã chốt trước inference (không chỉnh gold theo model), chốt quy ước dựa trên bảng mean IoU của cả 6 giả thuyết và giữ nguyên chuỗi trace cả hai lượt chạy.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:
