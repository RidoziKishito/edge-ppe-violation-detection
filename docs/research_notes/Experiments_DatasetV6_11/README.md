# Kết quả thực nghiệm trên Dataset V6.11 (02/12/2026)

Dataset: `quanghuy225/dataset-v6-11-tlcn` (train 1.567 / valid 341 / test 345, holdout Pictor 774).
Recipe chung mọi thí nghiệm: YOLO26n pretrained, AdamW lr 0.001, 100 epoch, mosaic 1.0, mixup 0.1, scale 0.5, imgsz 640, Kaggle T4 ×2.
Bảng CSV đầy đủ trong `tables/` (T1–T7, `size_ap_all.csv`, `edge_benchmark.csv`, `all_runs_long.csv`); biểu đồ `learning_curve.png`.

Nguồn: notebook `notebooks/01`–`08` chạy trên Kaggle (T4 ×2), `09` (edge) và `10` (tổng hợp bảng) chạy local trên output tải về. Notebook cũ chạy trên dataset trước V6.11 nằm ở `notebooks/old/`.

## T1 — Kết quả chính trên test (3 seed, trung bình ± độ lệch chuẩn)
| Model | mAP50-95 | mAP50 | helmet AP50 | no_helmet AP50 | vest AP50 | no_vest AP50 | AP_small |
|---|---|---|---|---|---|---|---|
| E0 Baseline YOLO26n | **0.485 ± 0.004** | 0.801 ± 0.002 | 0.891 | 0.517 ± 0.002 | 0.936 | 0.860 | 0.189 ± 0.003 |
| E1 DetectionHead (P2) | 0.477 ± 0.002 | **0.809 ± 0.005** | 0.888 | **0.542 ± 0.011** | 0.946 | 0.859 | 0.194 ± 0.014 |
| **E0 + A1 sampling (notebook 11)** | **0.490 ± 0.004** | 0.807 ± 0.004 | **0.904** | 0.538 ± 0.007 | 0.937 | 0.847 | **0.200 ± 0.007** |

P2 không cải thiện mAP50-95 và AP vật thể nhỏ một cách có ý nghĩa (chênh nằm trong độ lệch giữa seed); chỉ `no_helmet` AP50 tăng ~2,5 điểm.

## Edge (máy RTX 3050 Ti Laptop + Intel CPU, batch 1, 640 px — chưa phải Jetson)
| Model | Params | GFLOPs | ONNX FP16 CUDA (end-to-end) | ONNX FP32 CPU |
|---|---|---|---|---|
| E0 | 2.54 M | 5.39 | 8.7 ms (116 FPS) | 27.1 ms |
| E1 P2 | 2.61 M | 7.24 | 12.2 ms (82 FPS) | 48.1 ms |

P2 chậm hơn ~40% trên GPU và ~77% trên CPU. mAP50 giữ nguyên sau khi xuất ONNX FP16; mAP50-95 khi chấm bằng ONNX thấp hơn bản .pt (~0,02) ở cả FP32 lẫn FP16, do Ultralytics chấm ONNX với ảnh cố định 640×640 thay vì batch chữ nhật — không phải do giảm độ chính xác FP16.

## T3 — Ablation trên P2 (1 seed, so với E1 seed 42)
| Run | test mAP50-95 | test mAP50 | test no_helmet AP50 | AP_small test |
|---|---|---|---|---|
| E1 P2 | 0.474 | 0.808 | 0.535 | 0.179 |
| A1 + sampling vật thể nhỏ | 0.480 | 0.816 | **0.574** | 0.207 |
| A2 + crop | 0.480 | 0.822 | 0.572 | 0.207 |
| A3 + multi-scale | 0.482 | 0.815 | 0.553 | 0.209 |

Sampling (A1) là thay đổi có ích nhất: +3,9 điểm `no_helmet` AP50, không tốn thêm chi phí suy luận. Crop và multi-scale không cộng thêm. Mới 1 seed, cần chạy thêm seed để khẳng định.

## T4 — Domain shift (bỏ một nguồn khỏi train, chấm trên chính nguồn đó)
- CSS: đã thấy 0.298 vs chưa thấy 0.290 mAP50-95 → CSS khó do bản chất ảnh (người nhỏ, xa), không do thiếu dữ liệu cùng nguồn.
- Ultralytics: đã thấy 0.586 vs chưa thấy 0.374 → giảm mạnh; lưu ý bỏ Ultralytics cũng bỏ 41% ảnh train, nên phần giảm gồm cả mất dữ liệu.

## T5 — Learning curve (baseline, test mAP50-95)
25% 0.435 → 50% 0.463 → 75% 0.482 → 100% 0.490: đang chững lại. `no_helmet` AP50 gần như không đổi (0.50–0.52) → thêm dữ liệu cùng loại không giải quyết `no_helmet`; cần dữ liệu `no_helmet` chất lượng hơn (VD: frame CMOT camera thật).

## T6 — Nhãn teacher
Bỏ 354 ảnh nhãn teacher: test mAP50-95 0.490 → 0.467 (Mendeley 0.539 → 0.415) → nhãn teacher có ích, giữ lại.

## T7 — Holdout ngoài miền Pictor
Mọi model chỉ đạt mAP50 ~0.36–0.39 (vest AP50 ~0.16–0.21): khả năng tổng quát sang camera khác còn yếu — cần nêu là hạn chế.

## Notebook 11 — Baseline + A1 sampling (3 seed)
So với E0: no_helmet AP50 +2,1 (0.517 → 0.538, vượt độ lệch giữa seed), helmet AP50 +1,3, AP_small test +1,1, mAP50-95 +0,5; no_vest AP50 −1,3. GSNVB no_helmet AP50 0.410 → 0.485. Ngang P2 ở no_helmet nhưng mAP50-95 cao hơn và giữ nguyên tốc độ của baseline (8.7 ms ONNX FP16 GPU, 27 ms CPU). Pictor mAP50 0.355 (E0 0.366). → **Mô hình đề xuất cho edge: YOLO26n baseline + A1 sampling.**

## Kết luận và việc nên làm tiếp
1. Không có bằng chứng P2 tốt hơn baseline về độ chính xác tổng thể, trong khi chậm hơn 40–77% → với mục tiêu edge, **baseline YOLO26n là lựa chọn hợp lý hơn**; P2 chỉ có lợi nhỏ ở `no_helmet`.
2. **Sampling vật thể nhỏ (A1)** là cải tiến rẻ và hiệu quả nhất → nên chạy **E0 + A1 sampling** (baseline + sampling) 3 seed, và A1 trên P2 thêm 2 seed, để có kết luận chắc chắn.
3. Điểm yếu chính là `no_helmet` (~0.52 AP50, CSS ~0.1) và tổng quát ngoài miền (Pictor ~0.37 mAP50).
4. Latency trên Jetson thật vẫn cần đo; tỷ lệ E0/E1 ở trên là kết quả có thể chuyển sang.
