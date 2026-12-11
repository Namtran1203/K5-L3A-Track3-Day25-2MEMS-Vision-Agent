# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** TODO (khớp `group_name` trong group_info.json)  
**Model & hạ tầng:** TODO (vd: `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, ngrok)  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| `<DIEN_HO_TEN_NGUOI_1>` | `<DIEN_MSSV_NGUOI_1>` | Data, Probe & Core Pipeline Lead | Hoàn thiện toàn bộ code pipeline (`geometry.py`, `probe.py`, `converter.py`, `sweep.py`, `pipeline.py`, `overlay.py`, `prompts.py`), chuẩn bị & gán nhãn 7 ảnh BYOD (`probe`, `sweep`, `main`), phân tích mục 2, 3, 4, 7 |
| `<DIEN_HO_TEN_NGUOI_2>` | `<DIEN_MSSV_NGUOI_2>` | Infra, Sweep, Stress Test & QA Lead | Host `Qwen/Qwen3-VL-4B-Instruct` trên Colab T4 + ngrok, chuẩn bị & gán nhãn 6 ảnh stress (`abstention`, `injection`), chạy tuần tự pipeline trên endpoint thật, phân tích mục 1, 5, 6, 8 & QA nộp bài |

## 1. Dataset (BYOD)

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

Dữ liệu đối chiếu từ `submission/convention_probe.json` trên 3 ảnh `probe` (`damage`, `pod`, `invoice`) khi gọi endpoint `Qwen/Qwen3-VL-4B-Instruct`:

| image_id | category | raw_box | gold_box_norm1000 | converted_box_norm1000 | IoU |
|---|---|---|---|---|---|
| `<DIEN_PROBE_ID_1>` | `damage` | `<DIEN_RAW_BOX_1>` | `<DIEN_GOLD_BOX_1>` | `<DIEN_CONV_BOX_1>` | `<DIEN_IOU_1>` |
| `<DIEN_PROBE_ID_2>` | `pod` | `<DIEN_RAW_BOX_2>` | `<DIEN_GOLD_BOX_2>` | `<DIEN_CONV_BOX_2>` | `<DIEN_IOU_2>` |
| `<DIEN_PROBE_ID_3>` | `invoice` | `<DIEN_RAW_BOX_3>` | `<DIEN_GOLD_BOX_3>` | `<DIEN_CONV_BOX_3>` | `<DIEN_IOU_3>` |

Bảng mean IoU của 6 giả thuyết (`scale` × `order`):

| scale | order | mean_iou |
|---|---|---|
| `norm1000` | `xyxy` | `<DIEN_H_NORM1000_XYXY>` |
| `norm1000` | `yxyx` | `<DIEN_H_NORM1000_YXYX>` |
| `relative01` | `xyxy` | `<DIEN_H_REL01_XYXY>` |
| `relative01` | `yxyx` | `<DIEN_H_REL01_YXYX>` |
| `absolute_pixels` | `xyxy` | `<DIEN_H_ABS_XYXY>` |
| `absolute_pixels` | `yxyx` | `<DIEN_H_ABS_YXYX>` |

**Kết luận & phân tích:**
- Kết quả thăm dò thực nghiệm trên endpoint nhóm cho thấy quy ước thắng với `mean_iou` cao nhất (`<DIEN_BEST_MEAN_IOU>`) là **`inferred_scale = "<DIEN_INFERRED_SCALE>"`** và **`inferred_order = "<DIEN_INFERRED_ORDER>"`** (khớp với hằng số khai báo trong `submission/converter.py`).
- Việc đo thực nghiệm (probe) là bắt buộc thay vì đoán theo slide bài giảng hay model khác (ví dụ Gemini dùng `[ymin, xmin, ymax, xmax]` hoặc Qwen2.5-VL dùng pixel tuyệt đối), vì chỉ cần nhầm thứ tự trục hoặc thang đo là toàn bộ `IoU` và kiểm tra biên của pipeline sẽ sụp đổ.
- Hàm `to_standard_box(raw_box, img_w, img_h)` trong `submission/converter.py` quy đổi mọi toạ độ thô theo quy ước đã đo về `[xmin, ymin, xmax, ymax]` trên thang `0–1000`, tự sắp xếp lại nếu hai góc bị đảo (`xmin <= xmax`, `ymin <= ymax`) và kẹp (clip) vào `[0, 1000]`.

## 3. Token-Budget Sweep

Bảng kết quả từ `submission/token_sweep.csv` trên ảnh hư hại độ phân giải cao (`<DIEN_SWEEP_IMAGE_ID>`):

| max_pixels | visual_tokens | latency_ms | peak_memory_mb | pred_box_norm1000 | iou_damage | box_survived | trace_id |
|---|---|---|---|---|---|---|---|
| `<DIEN_MP_1>` | `<DIEN_VTOK_1>` | `<DIEN_LAT_1>` | `<DIEN_MEM_1>` | `<DIEN_BOX_1>` | `<DIEN_IOU_S1>` | `<DIEN_SURV_1>` | `<DIEN_TID_S1>` |
| `<DIEN_MP_2>` | `<DIEN_VTOK_2>` | `<DIEN_LAT_2>` | `<DIEN_MEM_2>` | `<DIEN_BOX_2>` | `<DIEN_IOU_S2>` | `<DIEN_SURV_2>` | `<DIEN_TID_S2>` |
| `<DIEN_MP_3>` | `<DIEN_VTOK_3>` | `<DIEN_LAT_3>` | `<DIEN_MEM_3>` | `<DIEN_BOX_3>` | `<DIEN_IOU_S3>` | `<DIEN_SURV_3>` | `<DIEN_TID_S3>` |
| `<DIEN_MP_4>` | `<DIEN_VTOK_4>` | `<DIEN_LAT_4>` | `<DIEN_MEM_4>` | `<DIEN_BOX_4>` | `<DIEN_IOU_S4>` | `<DIEN_SURV_4>` | `<DIEN_TID_S4>` |

- **Sweet spot (cấu hình khuyến nghị):** **`max_pixels = <DIEN_SWEET_SPOT>`** (mức ngân sách pixel thấp nhất mà `box_survived = True`, tức `iou_damage >= 0.5`).
- **Phân tích quan hệ giữa `max_pixels`, `visual_tokens`, `latency_ms` và `peak_memory_mb`:** Kiến trúc Qwen3-VL sử dụng `patch_size = 16` kết hợp spatial `merge = 2`, tương ứng bước lượng tử **32 px theo mỗi chiều** (mỗi visual token đại diện cho `32 × 32 = 1024` pixel). Khi tăng `max_pixels`, số lượng `visual_tokens` thực tế từ `image_grid_thw` tăng gần như tuyến tính, kéo theo cả thời gian sinh (`latency_ms`) và bộ nhớ đỉnh trên GPU T4 (`peak_memory_mb`) tăng lên do chi phí attention trên chuỗi token thị giác dài hơn. Ngược lại, ở các mức `max_pixels` quá thấp, ảnh bị thu nhỏ mạnh khiến chi tiết hư hại nhỏ bị mờ/nhoè và `IoU` giảm dưới ngưỡng `0.5`.
- **Lưu ý phạm vi áp dụng:** Sweet spot là cấu hình khuyến nghị của nhóm cho hệ thống thực tế; theo protocol của lab, hai lệnh `main` và `stress` không truyền tham số `max_pixels` nên các dự đoán ở mục 4–6 chạy ở mức mặc định của server Colab (`DEFAULT_MAX_PIXELS = 401408`).

## 4. Region IoU & Decision Accuracy

Kết quả đánh giá trên tập `main` (copy bảng per-image và chỉ số tổng hợp từ `outputs/metrics_auto.md`):

| image_id | category | handwriting | IoU | IoU@0.5 | decision | gold | decision ✓ | strict joint |
|---|---|---|---|---|---|---|---|---|
| `<DIEN_MAIN_DMG_ID>` | `damage` | `<DIEN_HW_1>` | `<DIEN_MIOU_1>` | `<DIEN_IPASS_1>` | `<DIEN_DEC_1>` | `<DIEN_GDEC_1>` | `<DIEN_DOK_1>` | `<DIEN_SJ_1>` |
| `<DIEN_MAIN_POD_ID>` | `pod` | `<DIEN_HW_2>` | `<DIEN_MIOU_2>` | `<DIEN_IPASS_2>` | `<DIEN_DEC_2>` | `<DIEN_GDEC_2>` | `<DIEN_DOK_2>` | `<DIEN_SJ_2>` |
| `<DIEN_MAIN_INV_ID>` | `invoice` | `<DIEN_HW_3>` | `<DIEN_MIOU_3>` | `<DIEN_IPASS_3>` | `<DIEN_DEC_3>` | `<DIEN_GDEC_3>` | `<DIEN_DOK_3>` | `<DIEN_SJ_3>` |

- **mIoU:** `<DIEN_MIOU_AVG>`
- **IoU@0.5:** `<DIEN_K_IOU>/3 = <DIEN_RATE_IOU> (95% Wilson CI [<DIEN_CI_IOU_LO>, <DIEN_CI_IOU_HI>])`
- **Decision accuracy:** `<DIEN_K_DEC>/3 = <DIEN_RATE_DEC> (95% Wilson CI [<DIEN_CI_DEC_LO>, <DIEN_CI_DEC_HI>])`
- **Strict joint pass** (decision đúng VÀ `IoU >= 0.5`): `<DIEN_K_SJ>/3 = <DIEN_RATE_SJ> (95% Wilson CI [<DIEN_CI_SJ_LO>, <DIEN_CI_SJ_HI>])`

Ma trận 2×2 đếm số ảnh tập `main` (tổng 3 ảnh):

| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| **Decision đúng** | `<DIEN_SO_STRICT_PASS>` | `<DIEN_SO_DUNG_DEC_SAI_BOX>` |
| **Decision sai** | `<DIEN_SO_DUNG_BOX_SAI_DEC>` | `<DIEN_SO_SAI_CA_HAI>` |

**Phân tích:**
- Ô **"Decision đúng nhưng Box sai (`IoU < 0.5`)"** là dạng lỗi nguy hiểm nhất trong hệ thống kiểm duyệt tự động vì kết luận cuối cùng nhìn có vẻ đúng nên dễ qua mặt người kiểm tra theo độ chính xác đơn thuần, nhưng thực chất model đang dựa vào suy đoán hoặc khoanh sai vùng bằng chứng (không có giá trị giải trình hay kiểm toán).
- Để hạn chế lỗi này, pipeline áp dụng chiến lược **Evidence-First** (buộc sinh `bbox_2d` trước `decision`) kết hợp hàm `enforce_consistency()` nhằm ép `ABSTAIN` khi thiếu box hoặc diện tích box vi phạm ngưỡng `(0.002, 0.90)`, và đánh giá bằng chỉ số **Strict Joint Pass** (chỉ tính đạt khi cả `decision` lẫn `IoU >= 0.5` cùng đúng).
- Với cỡ mẫu nhỏ (`N = 3`), khoảng tin cậy **Wilson 95% CI** rất rộng (ví dụ 2/3 cho CI `[0.21, 0.94]`), nên kết quả chỉ mang tính minh hoạ hành vi pipeline chứ chưa đủ kết luận thống kê cho triển khai production.

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

- **Ca chữ viết tay được chọn:** `image_id = <DIEN_IMAGE_ID_CHU_VIET_TAY>` (có `has_handwriting=true` trong `submission/gold.jsonl`)
- **`trace_id` tương ứng:** `<DIEN_TRACE_ID>` (trong `submission/raw_traces.jsonl`)
- **Overlay đối chiếu:**

![](overlays/<DIEN_IMAGE_ID_CHU_VIET_TAY>.png)

- **Dữ liệu quan sát thực tế:**
  - `gold_box_norm1000`: `<DIEN_HW_GOLD_BOX>` · `gold_decision`: `<DIEN_HW_GOLD_DECISION>`
  - `box_norm1000` (predicted): `<DIEN_HW_PRED_BOX>` · `decision`: `<DIEN_HW_PRED_DECISION>` · `IoU`: `<DIEN_HW_IOU>`
  - Trích `raw_response` của model: `` `<DIEN_HW_RAW_RESPONSE>` ``

**Mô tả & phân tích nguyên nhân gốc (chọn đúng 1 trong 2 phương án A hoặc B khớp với kết quả thật rồi xoá phương án còn lại):**
- **Phương án A (nếu model dự đoán ĐÚNG decision và khoanh ĐÚNG vùng chữ viết tay):** Trên overlay, khung xanh lá (`GOLD`) và khung đỏ (`PRED`) đều bám sát vùng chữ viết tay (`<DIEN_MO_TA_VI_TRI_CHU_VIET_TAY>`), đạt `IoU = <DIEN_HW_IOU>`. Trong `raw_response`, Qwen3-VL-4B đọc đúng nội dung viết tay (`<DIEN_NOI_DUNG_DOC_DUOC>`) và khớp với `claim_text` ở mức ngân sách mặc định của server (`DEFAULT_MAX_PIXELS = 401408`, đối chiếu với kết quả sweep ở Mục 3 cho thấy ngân sách này đủ chi tiết cho nét chữ rõ). Tuy nhiên, kết quả thành công trên 1 mẫu rõ nét vẫn tồn tại rủi ro/giới hạn: nét chữ nhỏ, viết ngoáy tiếng Việt nhiều dấu hoặc độ tương phản thấp dễ làm giảm độ chính xác OCR/grounding nếu thiếu bước zoom-in vào vùng quan tâm.
- **Phương án B (nếu model đọc SAI chữ viết tay, khoanh LỆCH vùng hoặc quyết định SAI):** Trên overlay, khung xanh lá (`GOLD`) nằm tại `<DIEN_VI_TRI_GOLD>` trong khi khung đỏ (`PRED`) lệch sang `<DIEN_VI_TRI_PRED>` (`IoU = <DIEN_HW_IOU>`), và trong `raw_response` model đọc nhầm thành `<DIEN_NOI_DUNG_DOC_NHAM>`. Phân tích theo 3 trục nguyên nhân gốc: (1) *Độ phân giải:* `main` chạy ở mặc định `401408` pixels nên nét chữ viết tay mảnh có thể mất chi tiết sau khi `smart_resize` về bội số 32 (đối chiếu bảng `token_sweep.csv` ở Mục 3 để thấy tác động của `max_pixels`); (2) *Ngôn ngữ / OCR:* mô hình VLM 4B lượng tử hoá 4-bit nhạy với nét chữ viết tay không chuẩn hoặc dấu câu/đơn vị tiền tệ; (3) *Grounding:* nhầm lẫn giữa các dòng chữ gần nhau nên khoanh lệch sang vùng lân cận, dẫn tới kéo sai `decision`. Hướng khắc phục đề xuất là nâng `max_pixels` lên mức sweet spot/cao hơn hoặc dùng cơ chế crop/zoom vào vùng ứng viên trước khi đọc lại.

## 8. Kết luận & hạn chế

TODO
