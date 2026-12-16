import glob, os, collections
import numpy as np
root = "D:/UTE/TLCN/Dataset/CMOT/annotations"
total_ids = 0; events = []
for split in ("CMOT-test", "CMOT-train", "CMOT-val"):
    for gt in sorted(glob.glob(f"{root}/{split}/*/gt.txt")):
        seq = os.path.basename(os.path.dirname(gt))
        a = np.loadtxt(gt, delimiter=",")
        if a.ndim == 1: a = a[None]
        a = a[np.isin(a[:, 7], (1, 2))]
        for tid in np.unique(a[:, 1]):
            total_ids += 1
            f = np.sort(a[a[:, 1] == tid, 0].astype(int))
            for prev, nxt in zip(f[:-1], f[1:]):
                if nxt - prev > 1:
                    events.append((split, seq, int(tid), int(prev), int(nxt), int(nxt - prev)))
print("person ids:", total_ids, "gaps total:", len(events))
for lo, hi in ((2, 25), (26, 60), (61, 10**9)):
    sel = [e for e in events if lo <= e[5] <= hi]
    print(f"gap {lo}-{hi} frames: {len(sel)}  seqs={sorted({e[0][5:]+'/'+e[1] for e in sel})}")
for e in sorted(events, key=lambda e: -e[5])[:25]:
    print(e)
