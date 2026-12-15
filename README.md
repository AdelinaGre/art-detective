# Art Detective

**Identify a painting from a photograph or a short video and see where the detail belongs in the original artwork.**

Art Detective is a computer vision project developed for a master's programme in Data Science. It searches a gallery of paintings from The Metropolitan Museum of Art. A visual match identifies a catalogue image. It cannot establish the authenticity of a physical artwork.

## What you can do

- Upload a photograph or take a snapshot to retrieve up to five candidates.
- Compare the fragment with the original painting using a projected green outline.
- Record a short video and review the annotated MP4 after recording stops.
- Download a map of the areas located across successfully tracked frames.
- Explore artwork and artist metadata from [The Met Collection API](https://metmuseum.github.io/).

## How recognition works

1. A fine-tuned ConvNeXt Tiny model encodes the query as a normalized feature vector.
2. FAISS searches 218,799 indexed representations of full paintings and local crops. Matches are grouped by artwork ID.
3. CLAHE enhances local contrast. SIFT descriptors, nearest-neighbour matching and Lowe’s ratio test establish point correspondences.
4. RANSAC estimates a homography. Projecting the query corners locates the fragment in the original painting.
5. The system combines visual similarity and geometric evidence to accept or reject a match.

The video engine uses adaptive sampling, temporal fusion, scene change detection and Lucas–Kanade optical flow. The selected configuration, `sparse_max3_sift768`, initially limits query matching to 768 descriptors and retries uncertain cases with the full set. The recording interface can also check individual frames when video tracking fails to stabilize.

## Evaluation

The collection contains 742 paintings. The search gallery includes 667 works, with 75 held out for open-set experiments. The evaluation used 164 synthetic clips, including 110 test videos covering 10 paintings and 11 scenarios, 33 validation videos, 20 open-set videos and one scene-change sequence.

| Test metric | Result |
| --- | ---: |
| Videos with at least one correct stable match | 95 / 110 |
| Correct stable frame coverage | 62.59% |
| Accuracy among stable predictions | 100% |
| Tracking coverage | 75.66% |
| Mean polygon IoU with correct tracking | 99.72% |
| Mean polygon IoU across all frames | 75.46% |
| Mean effective throughput on CPU | 25.55 FPS |

Nine test videos of the same painting triggered no inference. These clips contribute zero correct coverage. The open-set experiment observed no false acceptances on 20 clips from five unseen paintings. The results describe synthetic benchmarks of the video engine before later changes to the recording interface. They do not establish continuous 30 FPS or equivalent performance on real camera recordings.

## Project layout

- `app/streamlit_app.py` — Streamlit interface, camera capture and annotated results
- `src/inference/` — recognition pipeline
- `src/video/` — frame selection, recognition, tracking, visualization and evaluation
- `notebooks/` — available experiment notebooks, with saved outputs removed

## Running the application

This is a source distribution. **The original dataset, trained weights and FAISS index are not bundled.** A fresh clone alone cannot reproduce predictions. Use the existing project environment or restore the matching data and artifacts before launching.

The original setup uses Python, PyTorch, OpenCV, NumPy, pandas, Pillow, FAISS, Streamlit with Components v2, and the FFmpeg executable. Keep the original directory layout. Required resources include:

- `data/images/` and `data/queries_compact_v1/manifest.csv`
- `artifacts/cnn_v1/index_config.json` and `artifacts/cnn_v1/tiles.csv`
- `artifacts/stage8_v1/best_model.pt`, `confidence.json` and the matching `finetuned/` index and signature
- `artifacts/video_v1/optimization/best_engine_config.json` or the selected configuration from evaluation 10.12B

From the project root, in the prepared environment, run:

```bash
python -m streamlit run app/streamlit_app.py
```

Open the application over localhost or HTTPS for camera access. The original Colab notebooks assume a Google Drive folder named `ArtDetective_Owned`. Review the paths and installation cells before running experiments.

## Credits

Collection data and artwork references come from [The Metropolitan Museum of Art](https://www.metmuseum.org/art/collection). The interface also uses illustrative examples from Wikimedia Commons. Check the rights information for each work before redistributing any images.
