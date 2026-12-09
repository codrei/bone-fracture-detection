# Bone fracture detection - training scripts

Scripts that produced the Phase B results in `Bone_Fracture_EDA.ipynb`.
Run with the `bone-fracture` conda env (torch 2.6.0+cu124, ultralytics 8.4.150).

Order:

1. `build_dataset.py` - converts `prepared/split_manifest.csv` into two YOLO trees:
   `yolo_clean/` (leak-free, grouped by source) and `yolo_leaky/` (original Roboflow
   split). Polygons become boxes; 7 classes become 6. Images are symlinked.
2. `benchmark.py` - trains each architecture for 40 epochs under identical settings,
   writes `runs/benchmark_results.csv`. Resumable: re-running skips models already done.
3. `final_train.py` - trains the winner for 150 epochs (this run lost to the 40-epoch
   checkpoint; kept because that finding is reported in the notebook).
4. `compare_ckpt.py` - scores the 40- and 150-epoch checkpoints on val and test.
5. `leaky40.py` - trains the winner on the leaky split at matched 40-epoch settings.
6. `leak_same_testset.py` - the valid leakage measurement: both models scored on the
   SAME clean test set.

Note on `workers=3`: the host caps WSL2 at 8 GB RAM (`.wslconfig`). Eight dataloader
workers drove it into swap. Worker count affects loading speed only, not results.

Launch long runs detached, or they die with the terminal:

    setsid nohup python benchmark.py > bench.log 2>&1 < /dev/null &
