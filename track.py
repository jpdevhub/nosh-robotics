"""Two bright eggs on a dark surface. IDs denote trajectories, not contents."""

import sys, csv
import math
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment


def detect(frame):
    h, w = frame.shape[:2]
    hsv = cv.cvtColor(cv.GaussianBlur(frame, (7, 7), 2), cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (0, 0, 165), (179, 65, 255))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), "uint8"))
    found = []
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(c)
        if len(c) < 6 or not 0.006 < area / (h * w) < 0.24:
            continue
        ellipse = cv.fitEllipse(c)
        (x, y), (a, b), _ = ellipse
        if min(a, b) / max(a, b) < 0.55 or area / (0.7854 * a * b) < 0.84:
            continue
        found.append((area, np.array([x, y]), ellipse))
    return sorted(found, key=lambda d: -d[0])[:2]


class Tracker:
    def __init__(self, fps=24):
        self.keep = math.ceil(fps * 4)
        self.active = {}
        self.next_id = 1

    def step(self, frame):
        detections = detect(frame)
        ids = list(self.active)
        for k in ids:
            t = self.active[k]
            t[0] += t[1]
            t[1] *= 0.70 if t[3] else 1.0
            t[3] += 1
        used = set()
        # Lock reliable short moves first. Only then re-identify a carried egg.
        # The experiment has exactly two eggs, and one is usually stationary.
        for recent in (True, False):
            pool = [k for k in ids if (self.active[k][3] <= 3) == recent]
            free = [j for j in range(len(detections)) if j not in used]
            if not pool or not free:
                continue
            cost = np.zeros((len(pool), len(free)))
            for i, k in enumerate(pool):
                p, v, area, miss = self.active[k]
                for col, j in enumerate(free):
                    a, q, _ = detections[j]
                    dist = np.linalg.norm(p - q) / np.sqrt(area)
                    size = abs(np.log(a / area))
                    cost[i, col] = dist + size if recent else .18 * (dist + size)
            for i, col in zip(*linear_sum_assignment(cost)):
                if cost[i, col] > 1.25:
                    continue
                k, j = pool[i], free[col]
                p, v, area, _ = self.active[k]
                a, q, e = detections[j]
                # A large jump after an occlusion does not imply high velocity.
                velocity = .85 * v + .4 * (q - p) if recent else np.zeros(2)
                self.active[k] = [q.copy(), velocity, .8 * area + .2 * a, 0]
                used.add(j)
        for k in ids:
            if self.active[k][3] > self.keep:
                del self.active[k]
        for j, (a, q, e) in enumerate(detections):
            if j not in used and len(self.active) < 2:
                self.active[self.next_id] = [q.copy(), np.zeros(2), a, 0]
                self.next_id += 1
        for k, (p, v, area, miss) in self.active.items():
            if miss:
                continue
            color = (0, 200, 255) if k % 2 else (255, 130, 35)
            e = next(e for a, q, e in detections if np.array_equal(q, p))
            cv.ellipse(frame, e, (30, 30, 30), 6, cv.LINE_AA)
            cv.ellipse(frame, e, color, 4, cv.LINE_AA)
            cv.putText(
                frame,
                f"ID {k}",
                tuple(p.astype(int) - [23, -7]),
                0,
                0.68,
                (30, 30, 30),
                2,
            )
        return {k: t[0] for k, t in self.active.items() if t[3] == 0}


def run(src, out):
    cv.setNumThreads(1)
    cap = cv.VideoCapture(src)
    ok, f = cap.read()
    if not ok:
        raise ValueError("Cannot read video")
    writer = cv.VideoWriter(
        out, cv.VideoWriter_fourcc(*"mp4v"), cap.get(cv.CAP_PROP_FPS), f.shape[1::-1]
    )
    if not writer.isOpened():
        raise IOError(out)
    tracker = Tracker(cap.get(cv.CAP_PROP_FPS))
    with open(out + ".csv", "w") as log:
        rows = csv.writer(log)
        rows.writerow(["frame", "id", "x", "y"])
        n = 0
        while ok:
            for k, p in tracker.step(f).items():
                rows.writerow([n, k, *p])
            writer.write(f)
            ok, f = cap.read()
            n += 1
    writer.release()
    cap.release()
    print(n, "frames processed")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python track.py input.mp4 tracked.mp4")
    run(*sys.argv[1:])
