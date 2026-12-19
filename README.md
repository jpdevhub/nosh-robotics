# Egg segmentation and tracking

See [the experiment report](Nosh-Egg-Report.pdf) and [SlimSAM overlay review](review.jpg). Tasks 1–3 have measured results. [Watch the tracked experiment](https://drive.google.com/file/d/11RG8VmAaQeGHGDQKyLI65_RtP6fCaUIS/view). See Nosh-Tracked.csv for frame indices and pixel centres.

## Reproduce on macOS or Linux

Use Python 3.12, curl, shasum and unzip. Run from this directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash fetch.sh
python encode.py
python masks.py
python evaluate.py dev
python evaluate.py eval
python test.py
python report.py
```

The original archive and weights download separately. The dataset is [egg v1 by fire-bf7qe on Roboflow](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1), CC BY 4.0. Report images and overlays are resized and annotated derivatives. If Drive requires confirmation download the [original archive](https://drive.google.com/file/d/1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv/view) and unzip under data/ so data/train exists. Weights come from [Xenova SlimSAM](https://huggingface.co/Xenova/slimsam-77-uniform). Delete cache/ if images or model change. For a quick reproduction with bundled references, skip encode.py and masks.py.

## Walkthrough

1. common.py parses numeric source IDs. scenes.txt assigns related shots to one group. The archive folders are pooled. The split is fixed before development. Each prompts.txt line follows ascending numeric ID, with one x y horizontal-radius vertical-radius tuple per egg on a 90 px square. These approximate prompts are human-guided via AI visual inspection. No hand-painted masks.
2. encode.py caches 1024 px image embeddings on CPU. masks.py runs the prompt decoder and unions selected components. review.jpg shows green overlays. Water, glare and occlusion make some boundaries ambiguous.
3. classical.py contains baselines. arcs.py implements the selected algorithm. Each contour window supplies an ellipse hypothesis. Sample 64 points around it at two scales. A good shell has contrast across the rim, a neutral bright interior and little texture. Sorting then removing overlapping ellipses prevents repeated counts. A shadow inside a shell can score like a true edge. See image 29.
4. evaluate.py writes per-image confusion counts and metrics. selection.txt fixes the development winner before evaluation. The 22 pred/ files are binary masks. report.py renders the recorded experiment narrative and metrics. Update the narrative if changing trials or splits.
5. track.py uses a faster HSV mask for the dark table. It gates shape and area, then pairs detections with predicted centres by Hungarian assignment. A ten-frame timeout fragmented two eggs into nine IDs during hand movements. The revised tracker matches recent detections first. After three missed frames it allows larger jumps by scaling the cost by 0.18 and resetting velocity on recovery. Unseen tracks expire after four seconds. IDs have no raw or boiled meaning. No rotation measurement is claimed. The 60-second clip produced 1,317 centre measurements across 772 frames. Inspect seconds 19–24 and 27–34 for relocations. Counts measure coverage only. No hand-labelled identity benchmark was available. test.py separately checks known synthetic identities. Touching eggs may merge and new shots can reset IDs.

## Video and submission

- **Tracked output video (Google Drive):** [Watch the tracked experiment](https://drive.google.com/file/d/11RG8VmAaQeGHGDQKyLI65_RtP6fCaUIS/view) (`Nosh-Tracked.csv` contains the frame indices and pixel centres).
- **Source clip:** Use a permitted local copy of the [60-second source](https://www.youtube.com/watch?v=Y4JyV94y2_A) saved as `input.mp4` (original video by Mocomi).

```bash
python track.py input.mp4 tracked.mp4
ffmpeg -i tracked.mp4 -i input.mp4 -map 0:v -map '1:a?' -c:v libx264 -pix_fmt yuv420p -c:a aac -movflags +faststart final.mp4
```

The first egg begins on the left, travels right and returns. The second then travels right. Review this sequence to check identity continuity.

AI disclosure: OpenAI Codex assisted with visual prompts, group assignments, implementation, trial design, execution, error analysis and writing.
