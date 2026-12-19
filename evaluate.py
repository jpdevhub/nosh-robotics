from common import *
from classical import predict
import csv, sys


def metrics(p, g):
    tp = np.count_nonzero(p & g)
    fp = np.count_nonzero(p & ~g)
    fn = np.count_nonzero(g & ~p)
    return [
        tp,
        fp,
        fn,
        tp / max(1, tp + fp + fn),
        2 * tp / max(1, 2 * tp + fp + fn),
        tp / max(1, tp + fp),
        tp / max(1, tp + fn),
    ]


if __name__ == "__main__":
    part = sys.argv[1]
    methods = (
        ["otsu", "white", "oval", "edges", "arcs", "narrow"]
        if part == "dev"
        else [Path("selection.txt").read_text().strip()]
    )
    for m in methods:
        rows = []
        Path("pred").mkdir(exist_ok=True)
        for i in sorted(files):
            if split(i) != part:
                continue
            g = cv.imread(f"reference/{i}.png", 0) > 0
            p = predict(read(i), m)
            rows.append([i, scene[i], *metrics(p, g)])
            if part == "eval":
                cv.imwrite(f"pred/{i}.png", p.astype("uint8") * 255)
        with open(f"{part}_{m}.csv", "w") as f:
            w = csv.writer(f)
            w.writerow("id scene tp fp fn iou dice precision recall".split())
            w.writerows(rows)
        print(m, len(rows), np.mean([r[-4:] for r in rows], 0))
