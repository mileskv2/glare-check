# Scripts

These ran on my laptop after Colab credits ran out. They read and write a working folder, `~/glare_work` by default; set `GLARE_WORK` to use another one.

```
$GLARE_WORK/
  Deep_Learning_Final_Glare/   the notebook's project folder: WikiArt cache, history.json, model_*.pt
  openimages/                  made by prepare_openimages.py
  own_crops_art/               crops of my photos, rebuilt by real_finetune_check.py
```

| Script | What it does | Writes |
|---|---|---|
| `train_experiments_mac.py` | Trains the Section 9 experiments outside the notebook, with optional pauses (`--throttle`, `--cooldown`) so a fanless laptop doesn't overheat. Progress is saved after every epoch and an interrupted run resumes. | `model_<name>.pt`, `history.json` in `--folder` |
| `prepare_openimages.py` | Builds the Open Images test set (Section 7): samples photos with a verified "Picture frame" label, ranks them with CLIP, and crops each one with the notebook's frame pipeline. Needs `frame_ids.csv` in `$GLARE_WORK/openimages` (see the docstring). | `openimages/upload/openimages/` |
| `real_finetune_check.py` | Rebuilds the crops of my photos and trains a new final layer on real photos (Section 11). Run this first. | `results/real_finetune_results.csv` |
| `real_data_experiments.py` | Other heads on frozen features: max pooling, hand-made features, a pairwise ranking head, an ensemble. | `results/real_data_experiments.csv` |
| `real_finetune_layer4.py` | Fine-tunes layer4 and the head on real photos, 3 seeds per setup. | `results/real_finetune_layer4*.csv` |

The real-data scripts need my rated photos, which are not in this repository, so they show the method rather than run as-is. Their results are in `../results/`.

```bash
python scripts/train_experiments_mac.py --folder ~/glare_work/Deep_Learning_Final_Glare --bench   # time a few batches
python scripts/train_experiments_mac.py --folder ~/glare_work/Deep_Learning_Final_Glare --throttle 0.4 --cooldown 5
```
