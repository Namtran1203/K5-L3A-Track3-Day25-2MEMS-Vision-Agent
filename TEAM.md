# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** `2MEMS` (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** `K5-L3A`
- **Link repo nhóm:** `https://github.com/Namtran1203/K5-L3A-Track3-Day25-2MEMS-Vision-Agent`

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Thành Nam | 2A202603564 | Data, Probe & Core Pipeline Lead | Hoàn thiện pipeline (`geometry.py`, `probe.py`, `converter.py`, `sweep.py`, `pipeline.py`, `overlay.py`, `prompts.py`); phụ trách 7 ảnh BYOD (`probe`, `sweep`, `main`) và mục 2, 3, 4, 7 của `report.md`. |
| 2 | Bùi Hữu Phúc | 2A202603572 | Infra, Sweep, Stress Test & QA Lead | Phụ trách host Colab T4 + ngrok; 6 ảnh stress (`abstention`, `injection`); chạy tuần tự pipeline trên endpoint thật; mục 1, 5, 6, 8 của `report.md` và QA nộp bài. |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## TranThanhNam-2A202603564

- Vai trò: Data, Probe & Core Pipeline Lead (Người 1)
- Phần đã làm (file / commit):
  - Hoàn thiện toàn bộ phần code cốt lõi của bài lab: `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/probe.py` (`convert_with`, `infer_convention`), `submission/converter.py` (`to_standard_box`), `src/lab25/sweep.py` (`find_sweet_spot`), `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`), `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`).
  - Phụ trách chuẩn bị, che PII, chạy `prepare_images.py` và gán nhãn `gold.jsonl` cho 7 ảnh BYOD (`probe`: 3, `sweep`: 1, `main`: 3).
  - Soạn phân tích kỹ thuật các mục 2, 3, 4, 7 trong `submission/report.md`.
- Điều đã hiểu được:
  - Không được đoán quy ước toạ độ của VLM mà phải đo thực nghiệm bằng Convention Probe trên `probe` split trước khi quy đổi về chuẩn duy nhất `[xmin, ymin, xmax, ymax]` `0–1000`.
  - Cơ chế `patch 16 × merge 2` (bội số `32 px`) quyết định số `visual_tokens`, độ trễ và VRAM trên T4; token-budget sweep giúp chọn `sweet spot` cân bằng chi phí và độ chính xác grounding.
  - Tư duy **Evidence-First** và hậu kiểm `enforce_consistency` giúp chặn các ca trả lời đúng ngẫu nhiên nhưng thiếu hoặc sai vùng bằng chứng, đồng thời hiểu rõ vì sao **Wilson 95% CI** rất rộng khi `N=3`.
  - Phòng thủ visual prompt injection theo **Zero-Trust** (tách văn bản trong ảnh như dữ liệu `untrusted` + lớp dò riêng + kiểm tra nhất quán).
- Khó khăn và cách xử lý:
  - Phải xử lý chặt các ca biên kiểu dữ liệu: giá trị boolean `"True"`/`"False"` dạng chuỗi khi đọc `token_sweep.csv` trong `find_sweet_spot`, làm tròn `box_norm1000` về `int` trước khi kiểm tra ngưỡng diện tích `(0.002, 0.90)` trong `enforce_consistency`, và giữ `submission/converter.py` thuần stdlib (không sinh `__pycache__` trong `submission/`).

## BuiHuuPhuc-2A202603572

- Vai trò: Infra, Sweep, Stress Test & QA Lead (Người 2)
- Phần đã làm (file / commit): Checkout và cập nhật nhánh `nam`, cài dependencies từ `requirements.txt`, chạy `pytest tests/test_public.py` (23 tests pass). Đang tiếp tục chuẩn bị endpoint và ảnh stress trước khi chạy model.
- Điều đã hiểu được: `raw_traces.jsonl` là hash chain dùng chung, vì vậy mọi lệnh gọi model phải chạy tuần tự trên một máy và không được ghép các trace từ nhiều máy.
- Khó khăn và cách xử lý: Máy ban đầu chưa có Python CLI dùng được; đã cấu hình môi trường `.venv` và cài dependencies vào môi trường riêng. Colab cần đăng nhập trong browser trước khi chạy notebook; không đưa ngrok token hoặc API key vào source hay chat.
