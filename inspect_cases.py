from common import *


def panel(i):
    a = read(i)
    g = cv.imread(f"reference/{i}.png", 0) > 0
    p = cv.imread(f"pred/{i}.png", 0) > 0
    overlay = (a // 2).astype(int)
    overlay[p & g] += [75, 110, 0]
    overlay[p & ~g] += [0, 60, 127]
    overlay[g & ~p] += [127, 40, 90]
    return np.hstack(
        [
            a,
            cv.cvtColor(g.astype("uint8") * 255, cv.COLOR_GRAY2BGR),
            cv.cvtColor(p.astype("uint8") * 255, cv.COLOR_GRAY2BGR),
            overlay.astype("uint8"),
        ]
    )


if __name__ == "__main__":
    cv.imwrite(
        "/tmp/err.jpg",
        cv.resize(np.vstack([panel(i) for i in [29, 154, 103, 43]]), (640, 640)),
    )
