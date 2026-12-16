# Worker ReID dài hạn trên nền ByteTrack (15/12/2026)

> Trạng thái: Implemented. Đã đánh giá trên CMOT, chưa có clip ngoài để kiểm chứng độc lập.
> Báo cáo findings dạng viết sẵn cho report (tiếng Anh, kèm log và script đầy đủ): [FINDINGS.md](FINDINGS.md), bằng chứng trong [evidence/](evidence/).
> Code: [person_reid.py](../../../edge-pipeline/person_reid.py), [person_tracker.py](../../../edge-pipeline/person_tracker.py), [export_osnet_onnx.py](../../../edge-pipeline/tools/export_osnet_onnx.py), test: [test_person_reid.py](../../../edge-pipeline/tests/test_person_reid.py).

## Vì sao thêm

ByteTrack chỉ nối box theo vị trí, IoU và chuyển động ngắn hạn. Khi công nhân ra khỏi khung lâu hơn `track_buffer` (60 lần cập nhật, khoảng 2 giây) rồi quay lại, ByteTrack cấp ID mới. Hệ quả cho event engine:

- vi phạm cũ bị đóng với lý do `TRACK_ENDED`, sau đó một `START` mới được mở cho cùng một người;
- cooldown bị đặt lại, nên cùng một người có thể bị cảnh báo lặp lại;
- thống kê số người vi phạm bị thổi phồng.

Các ghi chú Task 3/20/22 từng loại ReID khỏi scope để pipeline nhẹ. Bản này giữ tinh thần đó: model ReID rất nhỏ (0,2 M tham số), chạy trên CPU, ID vẫn ẩn danh và chỉ có giá trị trong một run.

## Kiến trúc

```text
Person detector → ByteTrack (local_track_id) → IdentityManager (track_id ổn định) → WorkerState / WorkerEvent / logger / dashboard
```

- **ByteTrack** vẫn chịu trách nhiệm nối box giữa các frame liền nhau và mất dấu ngắn.
- **IdentityManager** chỉ quyết định khi ByteTrack tạo **track mới**. Nó so ngoại hình của track mới với những công nhân **đang khuất**. Nếu đủ giống thì dùng lại ID cũ, nếu không thì cấp ID mới.
- Phần còn lại của pipeline nhận `track_id` ổn định. ID gốc của ByteTrack vẫn được giữ trong trường `local_track_id`.
- Vòng đời track: công nhân đang khuất được báo là `lost`, và chỉ chuyển sang `removed` (đóng event bằng `TRACK_ENDED`) sau `--reid-memory` giây (mặc định 120).

### Đặc trưng ngoại hình
| Thành phần | Lựa chọn |
|---|---|
| Model | OSNet x0.25 (Zhou và cộng sự, ICCV 2019), trọng số MSMT17 từ model zoo của torchreid |
| Kích thước | 0,2 M tham số, khoảng 80 MFLOPs mỗi ảnh cắt, file ONNX 0,89 MB, đầu ra vector 512 chiều |
| Runtime | ONNX Runtime trên **CPU** với 2 thread (xem phần "Chi phí") |
| Dự phòng | Histogram HSV theo 3 vùng thân người nếu thiếu file model |
| Export | `tools/export_osnet_onnx.py` viết lại OSNet, nạp trọng số ở chế độ `strict=True`, so ONNX với PyTorch (sai lệch tối đa khoảng 2e-5) |

### So khớp
- Mỗi công nhân có kho tối đa 12 vector. Chỉ lấy ảnh cắt tốt: cao ít nhất 48 px, không chạm mép khung, IoU chồng với người khác ≤ 0,3.
- Điểm giống = cosine lớn nhất giữa vector của track mới và kho. Ghép theo kiểu tham lam một đối một, theo phần vượt ngưỡng.
- Ngưỡng mặc định **0,75** (lý do ở phần đánh giá).
- Mỗi lần cập nhật tính tối đa 4 ảnh cắt, ưu tiên track mới. Việc làm mới kho được chia đều theo ID để không dồn vào cùng một frame.

### Ràng buộc không gian và thời gian (bật mặc định, tắt bằng `--no-reid-spatial`)
Khoảng cách đo theo **chiều cao người** (h) để không phụ thuộc độ phân giải hay khoảng cách tới camera.

| Quy tắc | Tác dụng |
|---|---|
| Khoảng cách > 1,5h + 2h/s × thời gian vắng | Loại: nhanh hơn tốc độ đi bộ |
| Gần chỗ biến mất (≤ 1,5h) nhưng chiều cao box chênh quá 2 lần | Loại: không khớp phối cảnh (bỏ qua với box chạm mép) |
| Vắng ≤ 10 giây và xuất hiện gần (≤ 1,5h + 0,5h/s × thời gian vắng) hoặc ở cùng mép khung | Ngưỡng 0,75 → **0,65** |
| Vắng ≤ 10 giây và xuất hiện ở chỗ khác | Ngưỡng 0,75 → **0,80** |
| Có từ 2 người khuất trở lên cùng ở gần track mới | Không hạ ngưỡng: ở cảnh đông, vị trí không còn phân biệt được ai |

## Đánh giá trên CMOT

CMOT **không thuộc** Dataset V6.11 (nhãn là box cả người, không theo 4 lớp PPE). Vì vậy OSNet và detector PPE đều chưa từng thấy dữ liệu này. Đánh giá dùng 40 video có người (train, val và test đều là dữ liệu mới với OSNet), 121 công nhân, YOLO11n COCO làm detector người. Nhãn CMOT giữ nguyên ID khi người quay lại.

### Toàn hệ thống
| Cấu hình | IDF1 | MOTA | Đổi ID | Gộp nhầm | ID thừa | Quay lại giữ đúng ID | Tracking ms/frame |
|---|---|---|---|---|---|---|---|
| Chỉ ByteTrack | 0,508 | 0,380 | 399 | 2 | 112 | 1/9 | ~0,5–0,7 |
| + OSNet 0,60 | 0,536 | 0,392 | 292 | — | — | 5/9 | ~2,5 |
| **+ OSNet 0,75** | **0,528** | 0,392 | **308** | 6 | 85 | **5/9** | ~2,0 |
| + OSNet 0,80 | 0,524 | 0,392 | 317 | — | — | 3/9 | ~2,0 |
| **+ OSNet 0,75 + ràng buộc không gian và thời gian (mặc định)** | 0,528 | 0,392 | 308 | **5** | **81** | 4/9 | ~1,9 |

Định nghĩa: *gộp nhầm* là một ID dự đoán chứa từ 2 người thật trở lên (mỗi người ≥ 10 frame); *ID thừa* là tổng số ID dư so với số người thật. Có 16 lần người quay lại trong nhãn, nhưng YOLO11n không phát hiện được 7 lần, nên chỉ chấm được 9 lần.

### Riêng OSNet, trên box chuẩn từ nhãn (khoảng 11.000 ảnh cắt, 99 công nhân)
| Chỉ số | OSNet x0.25 | Histogram HSV |
|---|---|---|
| AUC cùng người / khác người | 0,927 | 0,894 |
| Rank-1 | 95,8% | 90,9% |
| Cosine trung bình, cùng người / khác người | 0,77 / 0,53 | 0,81 / 0,48 |

| Ngưỡng OSNet | Quay lại nhận đúng | Nhận nhầm người khác | Người mới bị gộp nhầm* |
|---|---|---|---|
| 0,60 | 96% | 4% | **70%** |
| **0,75** | 88% | 3% | 20% |
| 0,80 | 77% | 2% | 8% |
| 0,85 | 56% | 0,4% | 1,7% |

\* Phép đo khắt khe: người mới được so với **mọi** công nhân khác trong video. Hệ thống thật chỉ so với những người đang khuất.

**Kết luận chọn ngưỡng:** 0,60 cho IDF1 cao nhất trên CMOT, nhưng có nguy cơ gán vi phạm cho sai công nhân khi công trường đông. 0,75 giữ nguyên tỉ lệ nhận lại người quay lại (5/9) và giảm mạnh gộp nhầm.

### Các thí nghiệm phụ
- **OSNet x1.0** (2,2 M tham số) cho kết quả gần như giống hệt x0.25: ở ngưỡng 0,75 nhận đúng 87,5% so với 88,4%. Nút thắt nằm ở **dữ liệu** (đồng phục giống nhau, độ phân giải thấp), không phải kích thước model.
- Đổi cách tính điểm (trung bình top-3, vector trung bình của kho) hay gộp 3–5 ảnh trước khi quyết định đều không cải thiện đáng kể.
- **Ràng buộc không gian và thời gian**, chấm trên 14 lần xuất hiện thật trong nhãn có ảnh cắt tốt ở ngưỡng 0,75: không có ràng buộc thì 8/9 quay lại đúng và 1/5 người mới bị gộp nhầm; có ràng buộc thì 9/9 và 0/5. Trên toàn hệ thống, tác dụng chỉ ở mức 1–4 ca (bảng trên). Bản đầu chưa có quy tắc "nhiều người cùng gần" đạt IDF1 0,538 nhưng gộp nhầm tăng lên 8 ở các cảnh đông người. Các tham số đã được chỉnh trên chính CMOT, nên **không chỉnh tiếp trên bộ này**.

![Ví dụ ảnh cắt](reid_examples.jpg)

*Bên trái: cùng một công nhân trước và sau khi vắng mặt (+N frame). Bên phải: các cặp **khác người** có cosine cao nhất trong cùng video. Điểm ghi trên ảnh là cosine giữa hai ảnh cắt đơn lẻ, không phải điểm so với cả kho.*

## Rà soát nhãn CMOT
- Box trong nhãn khớp đúng vị trí người. Các video có tỉ lệ khớp thấp (0061, 0086, 0099, 0095, train/0097…) là do người quá nhỏ hoặc quay từ trên cao, YOLO11n không phát hiện được. Đây không phải lỗi nhãn.
- Chỉ có 9 trường hợp detector thấy rõ người mà nhãn không có, trên khoảng 6.200 frame lấy mẫu. Phần lớn là người ở mép khung, chỉ lộ một phần (theo quy ước MOT); có 1 ca bỏ sót thật ở 0072.
- Không có ID trùng trong cùng frame, không có ID bị tráo giữa hai người.
- Rà tay 31 trường hợp (chi tiết trong [cmot_gt_reid_verification.csv](cmot_gt_reid_verification.csv)):
  - 16/16 lần quay lại giữ ID đúng là cùng một người;
  - 13/15 trường hợp "ID cũ kết thúc rồi ID mới xuất hiện" đúng là người khác;
  - 2 trường hợp không kết luận được: test/0053 ID 2 → 7, train/0013 ID 1 → 6.
- Không cần sửa nhãn. Video train/0054 có đoạn giật hoặc nhảy frame (khoảng frame 369–473).

## Chi phí
| Đo trên RTX 3050 Ti Laptop | Thời gian |
|---|---|
| OSNet x0.25, CPU, 1 / 5 / 10 ảnh cắt | 3,4 / 15 / 29 ms |
| OSNet x0.25, CUDA, 1 ảnh cắt (tốn thêm khoảng 160 ms mỗi khi gặp kích thước batch mới) | ~13 ms |
| Tracking + ReID trung bình trên CMOT | ~2 ms/frame (cảnh đông nhất 0068: 5,8 ms) |

Với model nhỏ như OSNet x0.25, overhead của GPU laptop lớn hơn phần tính toán, nên mặc định chạy trên CPU. **Trên Jetson cần đo lại**, vì CPU ARM yếu hơn và RAM dùng chung với GPU, nên TensorRT FP16 trên GPU có thể là lựa chọn tốt hơn.

## Hạn chế
- Khác biệt dữ liệu: OSNet học trên người đi đường, còn công nhân mặc đồng phục và áo phản quang giống nhau. Đây là nguồn lỗi chính.
- Chỉ dựa vào ngoại hình và vị trí: công nhân thay áo khi ra khỏi khung sẽ bị coi là người mới.
- Mẫu "quay lại" trong CMOT rất nhỏ (9 lần chấm được), chưa đủ để công bố tỉ lệ nhận lại một cách chắc chắn.
- IDF1 tuyệt đối khoảng 0,53 chủ yếu do detector người: YOLO11n chỉ tìm được khoảng 44% số công nhân trong CMOT.
- ReID đổi tách nhầm lấy gộp nhầm: ByteTrack có 2 ca gộp nhầm và 112 ID thừa; ReID còn 5 ca gộp nhầm và 81 ID thừa.

## Hướng tiếp theo
1. Quay vài clip có công nhân cố ý ra rồi vào lại, gán ID bằng tay. Dùng làm bộ test độc lập, không dùng để chỉnh tham số.
2. Fine-tune OSNet tự giám sát: các đoạn track (tracklet) ByteTrack làm danh tính tạm; người xuất hiện cùng frame làm cặp khác nhau. CMOT train chỉ có 43 người, không đủ để fine-tune có giám sát.
3. Đo trên Jetson: OSNet trên CPU so với TensorRT FP16.
4. Thay detector người tốt hơn cho cảnh quay từ cao và người nhỏ. Cách này cải thiện IDF1 nhiều hơn chỉnh ReID.

## Cách tạo lại model
```bash
# Trọng số torchreid OSNet x0.25 MSMT17 (~3 MB):
#   https://drive.google.com/uc?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF
python edge-pipeline/tools/export_osnet_onnx.py --weights osnet_x0_25_msmt17.pt
# -> models/reid/osnet_x0_25_msmt17.onnx (được .gitignore bỏ qua)
```
