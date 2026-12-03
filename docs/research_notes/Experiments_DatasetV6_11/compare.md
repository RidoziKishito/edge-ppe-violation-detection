# So sánh các model PPE trên Dataset V6.11

Nguồn số liệu: notebook `notebooks/01`–`11` (train trên Kaggle T4 ×2, recipe chung: YOLO26n pretrained, AdamW lr 0.001, 100 epoch, mosaic 1.0, mixup 0.1, scale 0.5, imgsz 640). Chấm trên **test 345 ảnh** (support `no_helmet` = 154 box), holdout ngoài miền **Pictor 774 ảnh** (chỉ có helmet/vest). AP_small = COCO AP cho box < 32² px, tính lại cùng một cách cho mọi model. Latency đo ở notebook 09 trên RTX 3050 Ti Laptop / Intel CPU, batch 1, 640 px (chưa phải Jetson).

## 1. Các model ứng viên (3 seed, trung bình ± độ lệch chuẩn)

| Model | Notebook | mAP50-95 | mAP50 | helmet AP50 | no_helmet AP50 | vest AP50 | no_vest AP50 | AP_small | Pictor mAP50 | Params / GFLOPs | ONNX FP16 GPU | ONNX FP32 CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 Baseline YOLO26n | 01 | 0.485 ± 0.004 | 0.801 ± 0.002 | 0.891 | 0.517 ± 0.002 | 0.936 | **0.860** | 0.189 ± 0.003 | **0.366** | 2.54 M / 5.4 | **8.7 ms** | **27 ms** |
| E1 DetectionHead (P2) | 02 | 0.477 ± 0.002 | **0.809 ± 0.005** | 0.888 | **0.542 ± 0.011** | **0.946** | 0.859 | 0.194 ± 0.014 | 0.370 | 2.61 M / 7.2 | 12.2 ms | 48 ms |
| **E0 + A1 sampling** ⭐ | 11 | **0.490 ± 0.004** | 0.807 ± 0.004 | **0.904** | 0.538 ± 0.007 | 0.937 | 0.847 | **0.200 ± 0.007** | 0.355 | 2.54 M / 5.4 | **8.7 ms** | **27 ms** |

⭐ Model đề xuất cho edge: tốt nhất về mAP50-95, helmet và AP_small; `no_helmet` ngang P2; tốc độ bằng baseline (A1 chỉ đổi cách lấy mẫu khi train, không đổi kiến trúc).

## 2. Ablation trên P2 (1 seed = 42, so với E1 seed 42)

| Run | Notebook | mAP50-95 | mAP50 | no_helmet AP50 | no_vest AP50 | AP_small | Pictor mAP50 |
|---|---|---|---|---|---|---|---|
| E1 P2 | 02 | 0.474 | 0.808 | 0.535 | 0.858 | 0.179 | 0.361 |
| A1 P2 + sampling vật thể nhỏ | 03 | 0.480 | 0.816 | **0.574** | 0.854 | 0.207 | **0.388** |
| A2 P2 + sampling + crop | 04 | 0.480 | **0.822** | 0.572 | **0.875** | 0.207 | 0.378 |
| A3 P2 + sampling + crop + multi-scale | 05 | **0.482** | 0.815 | 0.553 | 0.855 | **0.209** | 0.370 |

Sampling (A1) đem lại phần lớn cải thiện; crop/multi-scale không cộng thêm rõ. Chỉ 1 seed — chênh < ~0,01 coi là nhiễu.

## 3. Thí nghiệm về dữ liệu (baseline, seed 42)

| Run | Notebook | Ảnh train | mAP50-95 | mAP50 | no_helmet AP50 |
|---|---|---|---|---|---|
| 25% train | 07 | ~390 | 0.435 | 0.780 | 0.504 |
| 50% train | 07 | ~780 | 0.463 | 0.791 | 0.495 |
| 75% train | 07 | ~1.170 | 0.482 | 0.806 | 0.515 |
| 100% train (E0) | 01 | 1.567 | 0.490 | 0.799 | 0.518 |
| Bỏ 354 ảnh nhãn teacher | 08 | 1.213 | 0.467 | 0.803 | 0.541 |

- Learning curve đang chững; `no_helmet` gần như không tăng theo lượng dữ liệu → cần dữ liệu `no_helmet` tốt hơn chứ không chỉ nhiều hơn.
- Nhãn teacher có ích cho mAP tổng (+2,3 điểm), giữ lại.

## 4. Domain shift — bỏ một nguồn khỏi train (notebook 06, P2, seed 42)

Chấm trên ảnh valid+test của chính nguồn bị bỏ.

| Nguồn bị bỏ | Model | mAP50-95 | mAP50 | no_helmet AP50 |
|---|---|---|---|---|
| CSS (96 ảnh) | E0 (đã thấy CSS) | 0.308 | 0.604 | 0.241 |
| | E1 P2 (đã thấy CSS) | 0.298 | 0.605 | 0.174 |
| | E2 P2 (chưa thấy CSS) | 0.290 | 0.611 | 0.231 |
| Ultralytics (224 ảnh) | E0 (đã thấy) | 0.598 | 0.841 | 0.694 |
| | E1 P2 (đã thấy) | 0.586 | 0.843 | 0.675 |
| | E2 P2 (chưa thấy) | 0.374 | 0.696 | 0.428 |

CSS khó do bản chất ảnh (người nhỏ, xa) dù có hay không có trong train. Bỏ Ultralytics làm giảm mạnh nhưng cũng mất 41% ảnh train → hai yếu tố lẫn nhau.

## 5. Theo nguồn trên test (trung bình seed)

| Nguồn (ảnh) | E0 mAP50-95 | E1 P2 | E0+A1 | E0 no_helmet AP50 | E1 P2 | E0+A1 |
|---|---|---|---|---|---|---|
| CSS (56) | 0.302 | 0.294 | 0.298 | 0.096 | 0.078 | 0.092 |
| GSNVB (100) | 0.447 | 0.441 | 0.456 | 0.410 | 0.421 | **0.485** |
| Mendeley (80) | 0.527 | 0.521 | 0.524 | 0.825 | **0.895** | 0.794 |
| Ultralytics (109) | 0.571 | 0.566 | 0.577 | 0.644 | 0.660 | 0.657 |

## 6. Kết luận
1. **Đổi kiến trúc sang P2 không đáng** cho edge: mAP50-95 thấp hơn baseline, AP_small không tăng có ý nghĩa, chậm hơn ~40% (GPU) / ~77% (CPU).
2. **A1 sampling vật thể nhỏ là cải tiến hiệu quả nhất** và không tốn chi phí suy luận → model chọn: **YOLO26n + A1 sampling** (notebook 11).
3. Điểm yếu còn lại: `no_helmet` (~0.54 AP50, CSS ~0.09) và tổng quát ngoài miền (Pictor mAP50 ~0.36).
4. Latency tuyệt đối trên Jetson cần đo trên thiết bị; tỷ lệ giữa các model ở đây là phần có thể chuyển sang.
