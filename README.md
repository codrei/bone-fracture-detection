# Bone fracture detection on X-rays: and what a leaky dataset hides

CS Elective 1 project by Marco Andrei R. Belen (individual). Detects fractures in X-ray images
with YOLO and tells you how far to trust the numbers.

**[Try the model in your browser](https://bone-fracture-demo.vercel.app)**: no install, nothing uploaded.

**The main finding is about the data, not the model.** The dataset's own public train/test split
puts augmented copies of the same X-ray in train and test. I measured what that is worth:

| Same model family, same 620 clean test images | mAP@50 | Recall |
|---|---|---|
| Trained on a leak-free split (grouped by source image) | **0.2264** | 0.25 |
| Trained on the original leaky split | 0.7173 | 0.65 |

That is a **3.17x inflation** (`prepared/runs/leakage_same_testset.json`): the original training
data contains source images for 565 of the 620 clean test images (91%). Published scores on this
dataset that look strong are closer to the second row than the first.

**The honest result is low:** the selected model (YOLO11n, 40 epochs) scores **mAP@50 0.2264**
(precision 0.34, recall 0.25) on the held-out test set of 620 images / 353 objects, scored once
after every other decision was made. It misses about three fractures in four, so it is a study
of method, not a diagnostic tool.

## What was done

- **Data preparation:** 4,148 images with polygon labels, 7 classes. One class had only 3
  objects and one was ambiguously named; merging them changed the imbalance from 202:1 to 2.4:1
  (7 classes became 6). 50.3% of label files are empty; I checked they are genuine negatives
  (the rate is the same across splits), so they were kept. 120 nearly blank images were set
  aside (4,028 usable). Polygons became boxes, images were letterboxed to 512.
- **Leak-free split:** all files sharing a source name stay in the same split
  (`GroupShuffleSplit`), 87.5/8.4/4.1 re-balanced to a larger test set.
- **Baselines and benchmark** (same data, 40 epochs, seed 42): from-scratch 0.0366 vs COCO
  pre-trained 0.1865 (5.1x, so transfer learning does most of the work). Validation mAP@50:
  YOLO11n 0.1865, YOLOv8n 0.1744, YOLO11s 0.1565, YOLOv8s 0.1540. The smallest model won.
  RT-DETR-l was stopped after 3 of 40 epochs (7.3x slower per epoch); the notebook records that
  as a resource decision, not as evidence the model is weak.
- **Cross-validation** (3 folds, grouped): mAP@50 0.1955 ± 0.0209.
- **Things that did not help, reported as such:** oversampling (0.1822) and undersampling
  (0.1349) did not beat the 0.1865 baseline; a learning-rate/optimiser grid stayed within
  noise; training for 150 epochs overfit (validation loss turned at epoch 14, early-stopped at
  epoch 53) and scored below the 40-epoch model on test (0.1666 vs 0.2264).
- **Packaging and robustness:** a model bundle with class names in index order, an inference
  function, and tests that malformed inputs are rejected with specific errors.
- **Desktop tester:** a tkinter app (see [`desktop/`](desktop/)).

Everything is in [`Bone_Fracture_EDA.ipynb`](Bone_Fracture_EDA.ipynb), with the saved outputs
visible. Re-running it does not retrain anything; it reads the result files in `prepared/runs/`.

## Layout

| Path | What |
|---|---|
| `Bone_Fracture_EDA.ipynb` | Data preparation, experiments and write-up, with outputs |
| `training_scripts/` | The scripts that produced every result (see its README for the order) |
| `prepared/` | Split manifest, excluded images, and `runs/` (result JSON/CSV, curves, confusion matrices, the 5 MB selected model `best.pt`) |
| `desktop/` | tkinter tester |
| `demo/` | Browser demo: the model exported to ONNX and run client-side with ONNX Runtime Web. Static files, nothing is uploaded. Serve the folder with any static server (e.g. `python -m http.server`). Checked against the Python pipeline on 11 sample images: same detections, same boxes, about 0.2 s per image. |
| `Bone-fracture-environment.yml` | Conda environment (Python 3.11, torch 2.6.0+cu124, ultralytics 8.4.150) |

## Running it

The dataset is **not** included. Download *bone fracture detection* (YOLOv8 format, version 4) from
[Kaggle](https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project) (a copy of the [Roboflow Universe original](https://universe.roboflow.com/veda/bone-fracture-detection-daoon/dataset/4)) and place it at `Bone Fracture/bone fracture detection.v4-v4.yolov8/` next to
the notebook. Then:

```
conda env create -f Bone-fracture-environment.yml     # or see the first cell of the notebook
conda activate bone-fracture
python training_scripts/build_dataset.py              # builds prepared/yolo_clean and yolo_leaky from the manifest
jupyter nbconvert --to notebook --execute Bone_Fracture_EDA.ipynb
```

Tested on WSL2 (Python 3.11, ultralytics 8.4.150, torch 2.6.0): the notebook ran start to
finish with no errors in under a minute, regenerated the committed split manifest unchanged,
and reproduced the headline numbers (0.2264, 0.7173, 3.17x, 0.1955 ± 0.0209). The rest of
the training scripts (`benchmark.py` onward) retrain and need an NVIDIA GPU; their paths now
resolve relative to the repo, but I have not re-run the retraining since moving them here.
Reading the notebook and using the tester needs no GPU.

## Data and credit

Dataset: [*bone fracture detection*, version 4](https://universe.roboflow.com/veda/bone-fracture-detection-daoon/dataset/4) by "veda" on Roboflow Universe, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I used the copy posted on Kaggle by Parisa Karimi Darabi ([link](https://www.kaggle.com/datasets/pkdarabi/bone-fracture-detection-computer-vision-project)). Changes I made: I rebuilt its train, validation and test split to remove duplicate images (see above). Models: Ultralytics
YOLO (YOLO11n, YOLOv8, RT-DETR).

## License

AGPL-3.0, because this code uses Ultralytics YOLO, which is AGPL-3.0. See `LICENSE`. The dataset keeps its own CC BY 4.0 license.

## Author

**Marco Andrei R. Belen**, Computer Science (Machine Learning) student, NU Lipa
[Portfolio](https://marcobelen.vercel.app) · [GitHub](https://github.com/codrei) · [LinkedIn](https://www.linkedin.com/in/marco-andrei-belen/)
