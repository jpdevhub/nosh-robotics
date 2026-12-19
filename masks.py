from encode import *

dec = model("prompt_encoder_mask_decoder")
pos = np.load("cache/pos.npy")
Path("reference").mkdir(exist_ok=True)
tiles = []
for i, line in zip(
    sorted(files), Path("prompts.txt").read_text().splitlines(), strict=True
):

    emb = np.load(f"cache/{i}.npy")
    mask = np.zeros((640, 640), np.uint8)
    for x, y, w, h in np.array(line.split(), int).reshape(-1, 4):
        points = [
            [[x, y]]
            + [
                [x + r * w * np.cos(t), y + r * h * np.sin(t)]
                for r in (inner, outer)
                for t in np.arange(8) * np.pi / 4
            ]
            for inner, outer in [(0.52, 1.28), (0.28, 1.55), (0.65, 1.14)]
        ]
        scores, logits = dec.run(
            None,
            dict(
                image_embeddings=emb,
                image_positional_embeddings=pos,
                input_points=np.array([points], "f") * (1024 / 90),
                input_labels=np.array([[[1] * 9 + [0] * 8] * 3], np.int64),
            ),
        )
        choices = logits.reshape(-1, 256, 256)
        yy, xx = np.mgrid[:256, :256] * 90 / 256
        prior = ((xx - x) / w) ** 2 + ((yy - y) / h) ** 2 < 1
        overlap = ((choices > 0) & prior).sum((1, 2)) / ((choices > 0) | prior).sum(
            (1, 2)
        )
        rank = scores.ravel() + overlap
        binary = (cv.resize(choices[rank.argmax()], (640, 640)) > 0).astype("uint8")
        _, cc = cv.connectedComponents(binary)
        label = cc[int(y * 640 / 90), int(x * 640 / 90)]
        if label:
            mask[cc == label] = 255
    cv.imwrite(f"reference/{i}.png", mask)
    a = read(i)
    a[mask > 0] = a[mask > 0] // 2 + [0, 120, 0]
    tiles.append((i, a))
grid(
    tiles + [(200 + j, np.zeros_like(a)) for j in range(110 - len(tiles))], "review.jpg"
)
