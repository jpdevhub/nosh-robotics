from common import *
import onnxruntime as ort


def model(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(
        name + "_quantized.onnx", opts, providers=["CPUExecutionProvider"]
    )


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    enc = model("vision_encoder")
    for i in sorted(files):
        p = Path(f"cache/{i}.npy")
        if p.exists():
            continue
        x = cv.resize(read(i)[:, :, ::-1], (1024, 1024))
        x = ((x / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype("f")
        emb, pos = enc.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})
        np.save("cache/pos.npy", pos)
        np.save(p, emb)
        print(i, flush=True)
