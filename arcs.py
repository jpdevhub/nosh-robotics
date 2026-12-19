import cv2 as cv
import numpy as np

T = np.arange(64) * np.pi / 32
UNIT = np.array([np.cos(T), np.sin(T)])


def arcs(image, strict=False):
    a = cv.resize(image, (256, 256), interpolation=cv.INTER_AREA)
    a = cv.GaussianBlur(a, (5, 5), 1.5)
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    s = cv.cvtColor(a, cv.COLOR_BGR2HSV)[:, :, 1]
    paths = []
    for channel in [gray, s]:
        for low in [9, 35]:
            edges = cv.Canny(channel, low, low * 2)
            paths.extend(cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0])
    ellipses = []
    for c in paths:
        if len(c) < 55:
            continue
        for length in [len(c), 80, 150]:
            for start in range(0, len(c) - length + 1, max(1, length // 2)):
                e = cv.fitEllipse(c[start : start + length])
                (x, y), (w, h), angle = e
                if (
                    0 < x < 256
                    and 0 < y < 256
                    and 30 < w < 155
                    and w <= h < 192
                    and w > 0.53 * h
                ):
                    ellipses.append([x, y, w / 2, h / 2, np.deg2rad(angle)])
    out = np.zeros_like(gray)
    if not ellipses:
        return np.zeros((640, 640), bool)
    x, y, u, v, t = np.array(ellipses).T[:, :, None]
    dx = u * np.cos(t) * UNIT[0] - v * np.sin(t) * UNIT[1]
    dy = u * np.sin(t) * UNIT[0] + v * np.cos(t) * UNIT[1]

    def sample(r):
        return a[
            np.clip(np.rint(y + r * dy), 0, 255).astype(int),
            np.clip(np.rint(x + r * dx), 0, 255).astype(int),
        ].astype("f")

    inner = np.concatenate([sample(r) for r in [0.2, 0.45, 0.7]], 1)
    color = inner.mean(1)
    noise = inner.std(1).mean(1)
    diff = np.abs(sample(0.9) - sample(1.10)).mean(2)
    support = np.minimum(diff / 28, 1).mean(1)
    scores = support + 0.0016 * color.mean(1) - 0.004 * np.ptp(color, 1) - 0.006 * noise
    if strict:
        scores = (
            0.6 * support
            + 0.4
            * np.minimum(np.abs(sample(0.95) - sample(1.05)).mean(2) / 14, 1).mean(1)
            + 0.0016 * color.mean(1)
            - 0.004 * np.ptp(color, 1)
            - 0.009 * noise
        )
    for j in scores.argsort()[::-1]:
        if out.any() and scores[j] < 0.84:
            break
        cx, cy, w, h, t = ellipses[j]
        mask = cv.ellipse(
            np.zeros_like(gray), ((cx, cy), (2 * w, 2 * h), np.rad2deg(t)), 255, -1
        )
        if cv.countNonZero(mask & out) > 0.1 * cv.countNonZero(mask):
            continue
        out |= mask
    return cv.resize(out, (640, 640), interpolation=cv.INTER_NEAREST) > 0
