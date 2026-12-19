from track import *
from evaluate import metrics

p = np.array([True, False, True])
assert metrics(p, p)[3:] == [1] * 4
assert metrics(p, ~p)[3:] == [0] * 4
tracker = Tracker()
for n in range(90):
    f = np.zeros((360, 640, 3), np.uint8)
    expected = [(125 + 2 * n, 140), (490 - n, 220)]
    for j, pos in enumerate(expected):
        if j == 0 and 25 <= n < 30:
            continue
        cv.ellipse(f, pos, (52, 38), n * (4 + j), 0, 360, (220, 230, 235), -1)
    ids = tracker.step(f)
    if n == 0:
        order = sorted(ids, key=lambda k: ids[k][0])
    for j, k in enumerate(order):
        if j == 0 and 25 <= n < 30:
            assert k not in ids
        else:
            assert np.linalg.norm(ids[k] - expected[j]) < 3
print("Passed metric checks and 90 synthetic frames with a five-frame dropout")

# One egg moves far while hidden for two seconds at 24 fps.
tracker = Tracker(24)
for n in range(52):
    f = np.zeros((360, 640, 3), np.uint8)
    cv.ellipse(f, (255, 180), (54, 43), 0, 0, 360, (235,)*3, -1)
    if n in (0, 51):
        cv.ellipse(f, (100 if n==0 else 520, 180), (51, 44), 0, 0, 360, (235,)*3, -1)
    positions = tracker.step(f)
    if n == 0:
        moving, fixed = sorted(positions, key=lambda k: positions[k][0])
    assert abs(positions[fixed][0]-255)<2
assert abs(positions[moving][0]-520)<2
print("Passed relocation test after 50 missing frames")
