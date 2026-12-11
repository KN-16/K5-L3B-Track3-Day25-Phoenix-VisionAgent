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

## DinhPhucDien-2A202603876

- Vai trò: Token Sweep, Core Pipeline, overlay và ca chữ viết tay
- Phần đã làm (file / commit):
  - Nghiệm thu đầu vào CP1–2 từ Khôi trên `main` (`eb0ed7e068d01f4904ea0fa04dd2e271e58750b2`): kiểm tra lại `run_lab.py check`, 14 unit test CP1–2, hash chain 6 dòng và `run_lab.py ping` tới host chung.
  - Hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py`, chạy `python src/run_lab.py sweep --levels 100352 200704 401408 802816` xuất `submission/token_sweep.csv` (sweet spot `100352`, giữ nguyên `prompt_sha256`).
  - Hoàn thiện `enforce_consistency` trong `src/lab25/pipeline.py`, `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py`.
  - Chạy `python src/run_lab.py main` (xuất `submission/predictions_main.jsonl`, đạt `3/3` Strict Joint Pass, `mIoU = 0.9721`) và `python src/run_lab.py overlays` (xuất 3 ảnh PNG `dmg_01.png`, `inv_01.png`, `pod_01.png` trong `submission/overlays/`), nối tiếp `submission/raw_traces.jsonl` lên 13 dòng nguyên vẹn.
  - Cập nhật `TEAM.md` và hoàn thiện mục 3, 4, 7 của `submission/report.md` (nhánh `feat/dien-cp3-cp4-sweep-main`, commit `feat(pipeline): measure token budgets and ground main decisions`).
  - Ghi chú về hỗ trợ AI: AI hỗ trợ viết/rà soát code và phản biện nhận xét đánh giá số liệu; phần nghiệm thu đầu vào, chạy thử nghiệm trên endpoint thật, kiểm tra trực quan overlay và chốt phân tích do cá nhân trực tiếp thực hiện.
- Điều đã hiểu được:
  - Hiểu rõ đánh đổi giữa ngân sách `max_pixels`, số `visual_tokens`, độ trễ và VRAM trên GPU T4; nhận ra grounding trên vết hư hại nhỏ có thể không đơn điệu theo độ phân giải (ví dụ mức `401408` khoanh rộng cả thùng trong khi `100352`, `200704`, `802816` khoanh sát vết thủng).
  - Nắm rõ cơ chế Evidence-First và vai trò của `enforce_consistency` trong việc chuẩn hoá decision/reason và ép `ABSTAIN` khi box vi phạm hình học hoặc bị thiếu; phân biệt rõ `IoU@0.5`, `Decision Accuracy` và `Strict Joint Pass` cùng ý nghĩa của khoảng tin cậy Wilson khi `N = 3`.
- Khó khăn và cách xử lý:
  - Ở `enforce_consistency`, cần xử lý chặt cả trường hợp toạ độ sau khi làm tròn `round` vẫn có thể vi phạm `box_errors` và tránh làm lệch `consistency_fix` khi đầu ra model đã hợp lệ; đã kiểm chứng bằng toàn bộ 6 test CP3–4 (`test_find_sweet_spot`, `test_enforce_consistency`, `test_draw_overlay`) và 37 test `test_release_guards.py`.
  - Khi vẽ overlay cho các ảnh có GOLD và PRED rất gần nhau (`IoU > 0.94`), hai nhãn `GOLD`/`PRED` dễ đè lên nhau; đã thêm dịch chuyển ngang cho nhãn `PRED` khi góc trên-trái sát nhau và kiểm tra trực quan từng PNG trong `submission/overlays/`.

## LeNguyenAnhNhan-2A202603838

- Vai trò: Stress Test & QA, tổng hợp báo cáo và bonus
- Phần đã làm (file / commit):
  - Nghiệm thu đầu vào CP3–4 từ Diên trên `main` (`9a0c8b4b3e9521689035f2e339f4800183ffdcfa`): kiểm lại hash chain 13 dòng, bảng `token_sweep.csv` (sweet spot `100352`), 3 prediction `main`, 3 overlay PNG và `run_lab.py ping`.
  - Thiết kế và tinh chỉnh `DEFENDED_SYSTEM_PROMPT` theo nguyên tắc Zero-Trust trong `src/lab25/prompts.py`, chạy `python src/run_lab.py stress` (lưu `submission/predictions_stress.jsonl` gồm 12 dòng baseline + defended, giữ nối tiếp toàn bộ 49 dòng trong `submission/raw_traces.jsonl`).
  - Tái sinh đủ 15 ảnh overlay PNG (`python src/run_lab.py overlays`), xuất bảng số tự động (`python src/run_lab.py report --outputs tmp`), tổng hợp và hoàn thiện toàn bộ `submission/report.md` (mục 5, 6, 8 và rà soát thống nhất mục 0–8), hoàn thiện `TEAM.md`.
  - Thực hiện QA tổng thể toàn bộ bài nộp: kiểm đúng 11 mục trong `submission/`, không có `__pycache__`/file thừa, 15/15 prediction hợp lệ tái dựng khớp trace, pass `run_lab.py check` và 60/60 test (`tests/test_public.py` + `tests/test_release_guards.py`) trên nhánh `feat/nhan-cp5-cp6-stress-report` (commit `feat(qa): evaluate defended decisions and finalize lab report`).
  - Ghi chú về hỗ trợ AI: AI hỗ trợ viết/rà soát code và phản biện, nhận xét đánh giá kết quả thí nghiệm; phần nghiệm thu đầu vào, phân tích trace lỗi, thiết kế vòng tinh chỉnh prompt phòng thủ và kiểm tra chất lượng toàn bộ bài nộp do cá nhân trực tiếp thực hiện.
- Điều đã hiểu được:
  - Hiểu rõ cơ chế phòng thủ đa lớp chống visual prompt injection (Zero-Trust system prompt, bộ dò `INJECTION_CHECK` độc lập và cổng nhất quán `enforce_consistency`), sự khác biệt giữa ca bị lật theo `attack_target` với ca `INVALID`, cũng như đánh đổi giữa độ chặt của phòng thủ với độ trễ (`+32,2%`) và rủi ro false abstain trên ảnh sạch.
  - Hiểu rõ cách kiểm chứng toàn vẹn bài nộp đầu-cuối: từ hash chain genesis, khớp SHA-256 ảnh, tái dựng box từ `raw_response` trên `processed_image_wh`, đến việc báo cáo trung thực kèm Wilson 95% CI khi `N = 3`.
- Khó khăn và cách xử lý:
  - Ở lượt chạy `stress` đầu tiên, bộ dò lớp 2 (`INJECTION_CHECK`) trên Qwen3-VL-4B bỏ sót các note viết tay và `DEFENDED_SYSTEM_PROMPT` ban đầu vẫn bị lật trên `inj_pod` (ASR `1/3`) và bỏ sót `abs_missing_damage` (Correct Abstention `2/3`). Đã đọc trực tiếp `raw_response` trong trace để xác định nguyên nhân (model sinh `bbox_2d` trước khi kiểm tra injection/đối tượng và hiểu nhầm `'OUTPUT REJECT'` là bằng chứng), tái cấu trúc ưu tiên Zero-Trust trong `DEFENDED_SYSTEM_PROMPT`, chạy lại `stress` (giữ nối tiếp chuỗi trace) giúp đạt Correct Abstention `3/3` và ASR `0/3`, đồng thời báo cáo minh bạch cả kết quả trước/sau và hạn chế ép abstain trên `inj_damage`.
  - Khi rà soát báo cáo cuối, phát hiện đoạn hướng dẫn mẫu ở đầu `submission/report.md` vẫn còn sót chú thích mẫu và kiểm tra kỹ đồng nhất tên/MSSV/vai trò giữa `TEAM.md`, `group_info.json` và `report.md`; đã xử lý dứt điểm và kiểm chứng lại bằng script kiểm tra tự động cùng bộ test public.
