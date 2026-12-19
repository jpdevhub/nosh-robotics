from pathlib import Path
import cv2 as cv, numpy as np

cv.setNumThreads(1)
files = {int(p.name.split("_")[2]): p for p in Path("data").rglob("*.jpg")}
assert len(files) == 110


def read(i):
    return cv.imread(str(files[i]))


def grid(pairs, path, size=90):
    tiles = [
        cv.putText(cv.resize(a, (size, size)), str(i), (2, 14), 0, 0.44, (0, 0, 255), 1)
        for i, a in sorted(pairs)
    ]
    cv.imwrite(
        path, np.vstack([np.hstack(tiles[j : j + 10]) for j in range(0, 110, 10)])
    )


if __name__ == "__main__":
    grid([(i, read(i)) for i in files], "/tmp/all.jpg")
scene = {
    int(i): line.split()[0]
    for line in Path("scenes.txt").read_text().splitlines()
    for i in line.split()[1:]
}
assert files.keys() == scene.keys()


def split(i):
    return "eval" if scene[i] in {"wood", "keyboard", "mat"} else "dev"


assert sum(split(i) == "eval" for i in files) == 22
