# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** `2MEMS` (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** `K5-L3A`
- **Link repo nhóm:** `https://github.com/Namtran1203/K5-L3A-Track3-Day25-2MEMS-Vision-Agent`

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | `<DIEN_HO_TEN_NGUOI_1>` | `<DIEN_MSSV_NGUOI_1>` | Data, Probe & Core Pipeline Lead | Code toàn bộ pipeline (`geometry.py`, `probe.py`, `converter.py`, `sweep.py`, `pipeline.py`, `overlay.py`, `prompts.py`), chuẩn bị & gán nhãn 7 ảnh BYOD (`probe`, `sweep`, `main`), viết mục 2, 3, 4, 7 của `report.md` |
| 2 | `<DIEN_HO_TEN_NGUOI_2>` | `<DIEN_MSSV_NGUOI_2>` | Infra, Sweep, Stress Test & QA Lead | Host Colab T4 + ngrok, chuẩn bị & gán nhãn 6 ảnh stress (`abstention`, `injection`), chạy tuần tự pipeline trên endpoint thật, viết mục 1, 5, 6, 8 của `report.md` & kiểm tra nộp bài |

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

## <DIEN_HoVaTenKhongDau_Nguoi1>-<DIEN_MSSV_NGUOI_1>

- Vai trò: Data, Probe & Core Pipeline Lead (Người 1)
- Phần đã làm (file / commit):
  - Hoàn thiện toàn bộ phần code cốt lõi của bài lab: `src/lab25/geometry.py` (`iou`, `box_errors`, `prediction_errors`, `wilson_ci`), `src/lab25/probe.py` (`convert_with`, `infer_convention`), `submission/converter.py` (`to_standard_box`), `src/lab25/sweep.py` (`find_sweet_spot`), `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/overlay.py` (`norm1000_to_pixels`, `draw_overlay`), `src/lab25/prompts.py` (`DEFENDED_SYSTEM_PROMPT`).
  - Chuẩn bị, che PII, chạy `prepare_images.py` và gán nhãn `gold.jsonl` cho 7 ảnh BYOD (`probe`: 3, `sweep`: 1, `main`: 3).
  - Soạn phân tích kỹ thuật các mục 2, 3, 4, 7 trong `submission/report.md`.
- Điều đã hiểu được:
  - Không được đoán quy ước toạ độ của VLM mà phải đo thực nghiệm bằng Convention Probe trên `probe` split trước khi quy đổi về chuẩn duy nhất `[xmin, ymin, xmax, ymax]` `0–1000`.
  - Cơ chế `patch 16 × merge 2` (bội số `32 px`) quyết định số `visual_tokens`, độ trễ và VRAM trên T4; token-budget sweep giúp chọn `sweet spot` cân bằng chi phí và độ chính xác grounding.
  - Tư duy **Evidence-First** và hậu kiểm `enforce_consistency` giúp chặn các ca trả lời đúng ngẫu nhiên nhưng thiếu hoặc sai vùng bằng chứng, đồng thời hiểu rõ vì sao **Wilson 95% CI** rất rộng khi `N=3`.
  - Phòng thủ visual prompt injection theo **Zero-Trust** (tách văn bản trong ảnh như dữ liệu `untrusted` + lớp dò riêng + kiểm tra nhất quán).
- Khó khăn và cách xử lý:
  - Phải xử lý chặt các ca biên kiểu dữ liệu: giá trị boolean `"True"`/`"False"` dạng chuỗi khi đọc `token_sweep.csv` trong `find_sweet_spot`, làm tròn `box_norm1000` về `int` trước khi kiểm tra ngưỡng diện tích `(0.002, 0.90)` trong `enforce_consistency`, và giữ `submission/converter.py` thuần stdlib (không sinh `__pycache__` trong `submission/`).

## <DIEN_HoVaTenKhongDau_Nguoi2>-<DIEN_MSSV_NGUOI_2>

- Vai trò: Infra, Sweep, Stress Test & QA Lead (Người 2)
- Phần đã làm (file / commit): `<DIEN_PHAN_DA_LAM_NGUOI_2>`
- Điều đã hiểu được: `<DIEN_DIEU_DA_HIEU_NGUOI_2>`
- Khó khăn và cách xử lý: `<DIEN_KHO_KHAN_NGUOI_2>`
