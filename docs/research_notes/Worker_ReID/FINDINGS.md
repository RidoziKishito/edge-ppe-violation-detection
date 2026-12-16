# Long-term worker re-identification: findings

Branch `Quang-Huy`, work of 15 and 16 December 2026. Sections 1 to 10 are written in report style and can be pasted into the thesis. Appendix A maps every number to the raw log, result file and script under [`evidence/`](evidence/). Appendix B lists what was not completed.

## 1. Summary

Anonymous worker IDs from ByteTrack break whenever a worker leaves the camera view for longer than the tracker buffer (about 2 s). The worker then returns with a new ID, so an open violation is closed and reopened and the same person is counted twice.

We added a lightweight appearance re-identification (ReID) layer on top of ByteTrack and evaluated it on CMOT, a public construction-site tracking dataset with identity labels. Three findings stand out.

(1) ReID makes worker identities more stable at a small cost. IDF1 rises from 0.508 to 0.528, identity switches drop by 23% (399 to 308), and 5 of 9 detectable re-entries keep their ID instead of 1 of 9. The extra cost is about 1.3 ms per frame on a laptop CPU.

(2) The ReID limit comes from the data, not the model size. Four pretrained ReID backbones from 0.2 M to 23.5 M parameters reach the same separation between workers (AUC 0.93). Workers in identical helmets and high-visibility vests look alike to every model.

(3) The person detector is the largest bottleneck. YOLO11n finds only about 54% of the annotated workers. Replacing it with YOLO11s raises IDF1 to 0.579 without ReID and 0.625 with ReID.

## 2. Method

The ReID layer only acts when ByteTrack starts a new track. It compares the appearance of that track with the workers who are currently out of view and either reuses an old worker ID or creates a new one. The rest of the pipeline (worker state, events, logs and dashboard) receives this stable ID.

Appearance is encoded by OSNet x0.25, an omni-scale convolutional network designed for person ReID, pretrained on the MSMT17 pedestrian dataset. It has 0.2 M parameters, the exported ONNX file is 0.89 MB, and it outputs a 512-dimensional vector. Each worker keeps a bank of up to 12 vectors taken from clear crops, meaning crops at least 48 px tall, away from the frame border and not overlapped by another person. A new track is scored by the highest cosine similarity against each bank and assigned greedily one to one. A worker is forgotten 120 s after leaving the view.

A spatio-temporal prior adjusts the decision with where and when the worker vanished. Distances are expressed in body heights so the rules do not depend on image resolution. It applies five rules:

(1) It rejects a match that would require moving faster than walking pace.

(2) It rejects a match at the same spot when the box height differs by more than a factor of 2.

(3) It lowers the threshold by 0.10 when the track appears near the exit point within 10 s.

(4) It raises the threshold by 0.05 when the track appears elsewhere within 10 s.

(5) It gives no bonus when two or more hidden workers vanished near the same spot.

## 3. Evaluation setup

CMOT contains fixed-camera construction videos at 25 fps with person boxes and identities that are kept when a worker leaves and returns. We used the 40 videos that contain people (121 workers, about 30,000 frames). None of the models in this study were trained on CMOT, and CMOT is not part of the four-label PPE training data. Two videos are stored at a lower resolution than their labels, so the labels were rescaled.

The study has two protocols. The ground-truth box protocol samples every fifth frame and keeps clear crops only, giving 10,991 crops of 99 workers; it measures the appearance model alone. The full-system protocol runs YOLO11n (COCO weights, confidence 0.1) and ByteTrack (high 0.2, low 0.1, new track 0.2, buffer 60) on every frame. It is scored with IDF1, MOTA and identity switches at IoU 0.5.

A re-entry is a labelled worker who is absent for at least 26 frames and then returns. There are 16 such events; YOLO11n misses the worker in 7 of them, so 9 events can be scored. All timings were measured on an RTX 3050 Ti Laptop GPU with a 16-thread CPU, ONNX Runtime 1.26 and PyTorch 2.7.1.

## 4. Runtime cost

OSNet x0.25 runs faster on the CPU than on the laptop GPU for the small batches that occur in practice. A single crop takes 3.4 ms on the CPU and 6.5 ms on the GPU. A separate profiling run measured 13 to 16 ms per GPU call for batch sizes 1 to 12, plus about 160 ms the first time each new batch size appears, because cuDNN re-tunes its kernels. The model therefore runs on two CPU threads and leaves the GPU to the detectors. At most four crops are embedded per frame, and new tracks are embedded first.

| Setting | 1 crop | 5 crops | 10 crops |
|---|---|---|---|
| ONNX Runtime, CPU | 3.4 ms | 15.2 ms | 29.1 ms |
| ONNX Runtime, CUDA (warm) | 6.5 ms | 10.4 ms | 15.4 ms |
| Colour histogram baseline, CPU | | 0.65 ms | |

Table 1. Appearance embedding latency per call on the laptop.

Inside the full pipeline, tracking plus ReID costs about 2 ms per frame on average, against 0.5 to 0.7 ms for ByteTrack alone. The most expensive video, a crowded scene, costs 5.8 ms per frame. Before the CPU placement and the four-crop cap, the same video cost about 52 ms per frame; this earlier measurement was taken during development and its log was not kept.

## 5. Appearance discrimination on ground-truth boxes

OSNet separates workers better than a colour histogram of three body stripes, but the margin is moderate. The mean cosine similarity is 0.77 for two crops of the same worker taken at least 2 s apart and 0.53 for two different workers in the same video.

| Measure | OSNet x0.25 | Colour histogram |
|---|---|---|
| AUC, same vs different worker | 0.927 | 0.894 |
| Rank-1 retrieval within a video | 95.8% | 90.9% |
| Mean cosine, same / different worker | 0.77 / 0.53 | 0.81 / 0.48 |
| Equal error rate | 15.4% | 18.7% |

Table 2. Appearance discrimination on 10,991 ground-truth crops of 99 workers.

Rank-1 retrieval is high because most videos contain few workers. The more relevant question is the decision threshold. A returning worker should clear it, while a newcomer should not be merged into someone already seen. We measured both cases. A returning worker is matched against all other workers of the video. A newcomer is simulated by removing the worker's own bank, so any accepted match is a false merge. This newcomer test is pessimistic, because the running system only compares against workers who are out of view.

| Threshold | Returning, correct | Returning, wrong worker | Returning, new ID | Newcomer merged |
|---|---|---|---|---|
| 0.60 | 96.1% | 3.9% | 0.0% | 70.3% |
| 0.65 | 95.8% | 3.8% | 0.4% | 53.4% |
| 0.70 | 94.5% | 3.5% | 2.0% | 35.0% |
| 0.75 | 89.2% | 2.7% | 8.2% | 19.9% |
| 0.80 | 76.9% | 1.7% | 21.5% | 7.8% |
| 0.85 | 56.3% | 0.5% | 43.2% | 1.7% |
| 0.90 | 30.5% | 0.0% | 69.4% | 0.0% |

Table 3. Threshold sweep for OSNet x0.25 on ground-truth crops.

The first threshold we tried, 0.60, merged 70% of simulated newcomers into an existing worker. A merge is the more harmful error for this system, because a violation would then be recorded against the wrong worker. We therefore chose 0.75. It keeps most returning workers and cuts simulated merges to about one in five. Changing the scoring to a top-3 mean or a bank centroid, or averaging 3 to 5 query crops, did not improve this trade-off.

## 6. Full-system results

On the full pipeline, ReID reduces identity switches and duplicate IDs at every threshold we tested.

| Configuration | IDF1 | MOTA | ID switches | Predicted IDs (121 true) | Re-entries keeping ID | Tracking time |
|---|---|---|---|---|---|---|
| ByteTrack only | 0.508 | 0.380 | 399 | 267 | 1 / 9 | 0.7 ms |
| + colour histogram (0.80) | 0.535 | 0.392 | 310 | 206 | 2 / 9 | 0.7 ms |
| + OSNet (0.60) | 0.536 | 0.392 | 292 | 187 | 5 / 9 | 2.5 ms |
| + OSNet (0.75) | 0.528 | 0.392 | 308 | 210 | 5 / 9 | 2.0 ms |
| + OSNet (0.80) | 0.524 | 0.392 | 317 | 222 | 3 / 9 | 2.0 ms |

Table 4. Full-system tracking on 40 CMOT videos with the YOLO11n person detector.

Two points deserve attention. First, the colour histogram reaches almost the same IDF1 as OSNet at the system level. OSNet's advantage shows in re-entries (5 against 2 of 9) and in fewer duplicate IDs. Second, IDF1 is highest at 0.60 on CMOT, because most CMOT scenes contain few workers. We keep 0.75 because crowded sites make the merge risk of Table 3 real.

Per video at threshold 0.60, IDF1 improves in 20 videos, stays within 0.005 in 13 (mostly single-worker videos) and drops by 0.03 to 0.06 in 7. The drops occur in videos where several workers wear the same vest.

## 7. Pretrained ReID backbones

We compared four public ReID models pretrained on MSMT17 under the same protocol. OSNet x1.0 is the full-width OSNet. OSNet-AIN x1.0 adds instance normalisation for better transfer to unseen domains. ResNet50 is a standard heavy ReID baseline.

| Backbone | Parameters | CPU time per crop | AUC | Rank-1 | Returning correct at ≤ 5% newcomer merges |
|---|---|---|---|---|---|
| OSNet x0.25 | 0.2 M | 3.4 ms | 0.927 | 96.1% | 69.9% (threshold 0.82) |
| OSNet x1.0 | 2.2 M | not measured | 0.934 | 95.6% | 65.3% (0.83) |
| OSNet-AIN x1.0 | 2.2 M | about 60 ms | 0.932 | 95.6% | 66.1% (0.83) |
| ResNet50 | 23.5 M | about 113 ms | 0.934 | 95.0% | 67.3% (0.90) |

Table 5. Pretrained ReID backbones on the same 10,991 ground-truth crops. CPU times for OSNet-AIN and ResNet50 were measured while another benchmark was running and are upper bounds. Rank-1 for OSNet x0.25 differs slightly from Table 2 because the 12-crop banks are drawn at random.

All four models land at the same level, although the largest is about 100 times bigger than the smallest. The domain-generalisation variant does not help either. The bottleneck is the visual similarity of uniformed workers at surveillance resolution, as shown in Figure 1, so OSNet x0.25 remains the right choice for the edge device. Further gains require construction-site training data or cues other than appearance.

![Figure 1](reid_examples.jpg)

Figure 1. Left: the same worker before and after leaving the view. Right: the most similar pair of different workers in four videos. Scores are cosine similarities between single crops.

## 8. Spatio-temporal prior

On the real appearance events of the ground truth, the prior removed the only false merge without losing a re-entry. We replayed each labelled appearance that happened while other workers were out of view and had a clear crop: 9 re-entries and 5 newcomers. In the corrected case, a newcomer entered from the left edge 8.8 s after a similar-looking worker left through the right edge.

| Threshold | Prior | Re-entries correct | Newcomers merged |
|---|---|---|---|
| 0.70 | off | 9 / 9 | 1 / 5 |
| 0.70 | on | 9 / 9 | 1 / 5 |
| 0.75 | off | 8 / 9 | 1 / 5 |
| 0.75 | on | 9 / 9 | 0 / 5 |
| 0.80 | off | 7 / 9 | 0 / 5 |
| 0.80 | on | 8 / 9 | 0 / 5 |

Table 6. Decisions on real CMOT appearance events, scored one by one with ground-truth boxes.

In the full system the effect is small and mixed. A first version without rule (5) gave the best IDF1 (0.538) but merged more workers in crowded scenes. There, several tracks break at once next to each other and each nearby hidden worker received the threshold bonus. Rule (5) removed those extra merges.

| Configuration (threshold 0.75) | IDF1 | ID switches | False merges | Extra IDs | Re-entries keeping ID |
|---|---|---|---|---|---|
| ByteTrack only | 0.508 | 399 | 2 | 112 | 1 / 9 |
| OSNet, no prior | 0.528 | 308 | 6 | 85 | 5 / 9 |
| OSNet, prior without rule (5) | 0.538 | 297 | 8 | 77 | 4 / 9 |
| OSNet, final prior | 0.528 | 308 | 5 | 81 | 4 / 9 |

Table 7. Full-system effect of the spatio-temporal prior. A false merge is a predicted ID that covers two or more true workers for at least 10 frames each. Extra IDs count predicted IDs beyond one per true worker.

The differences between the prior settings are one to four cases. Because the rules were adjusted on the same small dataset, we report the prior as a physically motivated safeguard that slightly reduces merges, not as a proven improvement. The table also shows the basic trade-off of ReID: it turns fragmentation (112 extra IDs) into a smaller number of merges (5 to 6).

## 9. Person detector

The person detector limits tracking more than ReID does. YOLO11n detects 54% of annotated workers, and many CMOT cameras look down from height at small figures. YOLO11s at the same input size detects 64% and raises IDF1 by 0.07 without ReID and by 0.10 with ReID.

| Detector (input 640) | Tracker | Recall | Precision | IDF1 | MOTA | ID switches | Re-entries keeping ID |
|---|---|---|---|---|---|---|---|
| YOLO11n | ByteTrack | 0.538 | 0.779 | 0.508 | 0.380 | 399 | 1 / 9 |
| YOLO11n | + ReID | 0.536 | 0.793 | 0.528 | 0.392 | 308 | 4 / 9 |
| YOLO11s | ByteTrack | 0.641 | 0.840 | 0.579 | 0.512 | 457 | 0 / 9 |
| YOLO11s | + ReID | 0.638 | 0.852 | 0.625 | 0.523 | 334 | 3 / 9 |

Table 8. Effect of the person detector on CMOT tracking. ReID uses threshold 0.75 with the final prior.

Identity switches rise with YOLO11s because it tracks more workers, which creates more chances to switch. Detection time was 13.6 ms per frame for both models. That measurement used PyTorch FP32 on the laptop GPU, where fixed overhead dominates, so it does not predict the edge latency. The runs for YOLO11m and for 960-pixel input were interrupted and are not reported.

## 10. Reliability of the CMOT labels

The labels are reliable enough for this study. We checked them in four ways.

(1) Alignment. Drawing the boxes on the frames showed that they sit on the workers. In 12 of 40 videos YOLO11n matches fewer than half of the labelled boxes, but visual inspection showed tiny or top-down workers, not misplaced labels.

(2) Missing people. Over 6,078 sampled frames, YOLO11n produced only 9 confident person boxes without a label. Most were partial bodies at the frame edge, which tracking datasets usually leave unlabelled; one was a genuine omission.

(3) Identity consistency. No identity appears twice in a frame. The 9 abrupt box changes we found are re-drawn boxes during occlusion, not identity swaps.

(4) Manual review of every re-entry and every case where a new identity starts after another ends, 31 cases in total. All 16 re-entries show the same worker, 13 of 15 new identities are different workers, and 2 cases cannot be decided from the footage. No label was changed.

## 11. Limitations

The study has five limitations.

(1) Only 9 re-entry events can be scored with YOLO11n, so the re-entry rate is an indication, not a statistically firm result.

(2) Thresholds and prior rules were tuned on CMOT itself, with no held-out set.

(3) All models were trained on pedestrians and struggle with identical PPE uniforms.

(4) A worker who changes clothes while out of view becomes a new worker.

(5) Timings come from a laptop, and the ReID placement (CPU against GPU) must be measured again on the Jetson target.

## Appendix A. Evidence index

All files are under [`evidence/`](evidence/). Scripts were run from a scratch folder, with the CMOT dataset at `D:/UTE/TLCN/Dataset/CMOT` and the `edge-pipeline` folder on the Python path. Cached feature files (`*.npz`, 23 MB to 90 MB each) were not kept; the scripts rebuild them.

| Item | Raw log | Result file | Script |
|---|---|---|---|
| Table 1, latency | `logs/bench.txt`, `logs/prof.txt` | | `scripts/bench_reid.py`, `scripts/prof.py` |
| Per-video timing and unique IDs, 4 videos | `logs/e2e.txt` | | `scripts/e2e_reid.py` |
| Table 2, discrimination | `logs/eval.log` | `results/eval_A.json`, `results/eval_all.json` (key `A`) | `scripts/eval_reid_cmot.py` |
| Table 3, threshold sweep | | `results/sweep.json` | `scripts/sweep.py` |
| Scoring variants and OSNet x1.0 sweep | | `results/sweep2.json`, `results/sweep2_x1.json` | `scripts/sweep2.py`, `scripts/sweep2_x1.py` |
| Table 4, full system 0.60 and histogram | `logs/eval.log` | `results/eval_all.json` (keys `B_*`) | `scripts/eval_reid_cmot.py` |
| Table 4, thresholds 0.75 and 0.80 | `logs/eval_b_thr.log` | `results/eval_b_thr.json` | `scripts/eval_b_thr.py` |
| Table 5, backbones | | `results/eval_reid_models.json` | `scripts/eval_reid_models.py`, `scripts/reid_models.py` |
| Table 6, real events | | `results/eval_events.json` | `scripts/eval_events.py` |
| Table 7, prior without rule (5) | `logs/eval_sys2.log`, `logs/eval_sys2_detail.log` | `results/eval_sys2.json`, `results/eval_sys2_detail.json` | `scripts/eval_sys2.py`, `scripts/eval_sys2_detail.py` |
| Table 7, final prior | `logs/eval_sys3.log` | `results/eval_sys3_detail.json` | `scripts/eval_sys2_detail.py` |
| Table 8, detectors | `logs/eval_det.log`, `logs/eval_det_sm640.log` | `results/eval_det_n640.json`, `results/eval_det_sm640.json` | `scripts/eval_det.py` |
| Section 10, label audit | `logs/audit.log` | `results/audit_cmot.json` | `scripts/audit_cmot.py`, `scripts/gaps.py`, `scripts/frag.py` |
| Section 10, manual review | | `results/review_items.json`, [`cmot_gt_reid_verification.csv`](cmot_gt_reid_verification.csv) | `scripts/review.py`, `scripts/ctx.py`, `scripts/fragviz.py` |
| Figure 1 | | | `scripts/viz_docs.py` |
| Audit figures | | `figures/gt_bad.jpg`, `figures/cmot_missing_examples.jpg`, `figures/frag_pairs.jpg`, `figures/ctx.jpg`, `figures/review_0.jpg` to `figures/review_5.jpg` | `scripts/drawgt.py`, `scripts/audit_cmot.py` |

Table A.1. Evidence for each table and figure.

Two numbers in this report are not backed by a log file. The first is the 52 ms per frame measured on the densest video before the CPU placement and crop cap; that run's output was overwritten by the later run in `logs/e2e.txt`. The second is the CPU time of OSNet-AIN and ResNet50, which was printed during development and not saved.

## Appendix B. Not completed

The following items were not completed.

- The detector runs for YOLO11m at 640 and for all models at 960 were interrupted when the session ended.
- The full pipeline has not yet been run with the YOLO26n PPE detector on a demo video.
- There is no independent test set of re-entries. A few recorded clips with workers leaving and returning, labelled by hand, would give the first unbiased re-entry rate.
