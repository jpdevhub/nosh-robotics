import cv2 as cv
import numpy as np


def predict(image, method):
    if method in ("arcs", "narrow"):
        from arcs import arcs

        return arcs(image, method == "narrow")
    a = cv.GaussianBlur(cv.resize(image, (320, 320)), (5, 5), 1.3)
    _, s, v = cv.split(cv.cvtColor(a, cv.COLOR_BGR2HSV))
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    if method == "otsu":
        out = cv.threshold(gray, 0, 255, cv.THRESH_OTSU)[1]
    elif method == "white":
        out = cv.morphologyEx(
            ((s < 55) & (v > 150)).astype("uint8"),
            cv.MORPH_CLOSE,
            np.ones((7, 7), "uint8"),
        )
    else:
        out = np.zeros_like(gray)
        candidates = []
        maps = [(v > t) & (s < 65) for t in range(100, 241, 20)]
        if method == "edges":
            maps.extend([gray > t for t in range(40, 236, 15)])
            maps.append(cv.Canny(gray, 15, 45) > 0)
        for m in maps:
            m = cv.morphologyEx(
                m.astype("uint8"), cv.MORPH_CLOSE, np.ones((5, 5), "uint8")
            )
            for c in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
                area = cv.contourArea(c)
                if len(c) < 6 or not 1800 < area < 36000:
                    continue
                e = cv.fitEllipse(c)
                (x, y), (w, h), angle = e
                if min(w, h) < 36 or max(w, h) > 240 or min(w, h) / max(w, h) < 0.52:
                    continue
                fit = area / (0.7854 * w * h)
                if not 0.80 < fit < 1.12:
                    continue
                compact = 4 * np.pi * area / cv.arcLength(c, True) ** 2
                if compact < 0.42:
                    continue
                region = cv.ellipse(np.zeros_like(gray), e, 255, -1)
                sat = cv.mean(s, mask=region)[0]
                brightness, sd = cv.meanStdDev(gray, mask=region)
                score = (
                    compact
                    + 0.6 * fit
                    + 0.003 * brightness.item()
                    - 0.004 * sat
                    - 0.005 * sd.item()
                )
                candidates.append((score, e, region))
        for score, e, r in sorted(candidates, key=lambda z: -z[0]):
            if out.any() and (
                score < 1.58 or cv.countNonZero(out & r) > 0.12 * cv.countNonZero(r)
            ):
                continue
            out |= r
            if method == "oval":
                break
    return cv.resize(out, (640, 640), interpolation=cv.INTER_NEAREST) > 0
