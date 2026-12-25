<h1 align="center">Glare Check</h1>

<p align="center">Detecting glare and reflections in phone photos of framed art</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-ResNet--50-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/data-synthetic%20%2B%20134%20hand--rated%20photos-1f3a5f" alt="data">
  <img src="https://img.shields.io/badge/McGill-MGSC%20673-a6192e" alt="course">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license"></a>
  <a href="https://colab.research.google.com/github/mileskv2/glare-check/blob/main/glare_check.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

<p align="center">
  <img src="assets/hero_glare_scale.png" width="900" alt="Five of my photos rated from 1 (no glare) to 5 (severe)">
</p>

<p align="center">
  <a href="#try-it">Try it</a> ·
  <a href="#why-detect-glare-and-reflections-instead-of-removing-them">Why</a> ·
  <a href="#training-on-synthetic-reflections">Data</a> ·
  <a href="#model-and-transfer-learning-setups">Model</a> ·
  <a href="#checked-against-karpathys-training-recipe">Recipe</a> ·
  <a href="#results-on-real-photos">Results</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#repository">Repository</a>
</p>

## Abstract

Photos of framed art usually pick up reflections from the glass. I trained a ResNet-50 to score glare using only synthetic data (WikiArt paintings with COCO photos blended on top as fake reflections) and tested it on photos I took and rated by hand, plus photos of framed pictures from Open Images. Fine-tuned pre-trained models separate glare from no glare on my own held-out pieces (AUC 0.77 for the model chosen in advance, up to 0.92 for later variants), but none transfer well to other people's photos (AUC 0.50 to 0.66), where counting near-white pixels does as well. Within a piece, the model mostly ranks photos by brightness. Retraining only the final layer on my rated photos raised the AUC on other people's photos from 0.61 to 0.74, a promising but not yet statistically clear gain.

## Try it

```bash
git clone https://github.com/mileskv2/glare-check.git && cd glare-check
pip install -r requirements.txt
# download model_late_layers_lr1e-4_10ep.pt from the v1.0 release and put it next to predict.py
# (or: gh release download v1.0 -R mileskv2/glare-check -p '*.pt')
python predict.py photo.jpg                     # glare score and keep / retake
python predict.py shot1.jpg shot2.jpg shot3.jpg # several shots of one piece, best first
```

```
  +3.17  retake  IMG_9414.jpg  [frame found (0.64)]  <- best shot
 +16.99  retake  IMG_9412.jpg  [frame found (0.40)]
 +17.60  retake  IMG_9415.jpg  [frame found (0.76)]
```

The script finds the frame, crops to the glass and scores it. It runs on a CPU, an Apple GPU or CUDA, and the first run downloads the OWL-ViT frame detector from Hugging Face. Ranking several shots works better than the keep / retake threshold, which was chosen on my first photo set and also rejects many good photos. In the example above, the shot it picks is the one I rated lowest for glare.

## Why detect glare and reflections instead of removing them

I'm building a mobile app that works with phone photos of framed art. Once most of the interface was built, I noticed that every photo I took of one of my own framed pieces looked bad because of reflections in the glass. Apple's built-in rectangle detection found the piece and straightened it well enough. For glare, I first tried a parallax approach, where the user moves the camera and only the best frame is kept, but most frames still had reflections in them. Then I tried flash subtraction, taking one photo with flash and one without and subtracting them so the room's reflections cancel out. It sometimes worked, but not reliably enough to count on.

Nothing removed glare and reflections consistently, so I decided the app at least needs a quality check that tells the user to retake a photo before it is saved. The model gives every capture a glare score, and the app can either ask for a retake when the score is too high or keep the lowest-scoring photo when the user takes several (best-of-N). Removing glare is the next step, but it needs a big dataset with many photos of the same pieces, which I don't have.

By glare I mean anything the glass adds to the photo: bright hotspots from lamps and windows, and reflections of the room, the doorway or me holding the phone. This project asks whether a model trained only on synthetic reflections can score real photos of framed art, and what the model responds to when it does.

<p align="center">
  <img src="assets/pipeline.png" width="900" alt="Find the frame, straighten it, crop to the glass, score it">
</p>

## Training on synthetic reflections

There is no public dataset of glare on framed art, so the training data is synthetic. Each training image is a WikiArt painting T with a COCO photo R blended on top, M = T + gR − T·gR, where g is the strength. The label is clean (g = 0) or reflection (g ≥ 0.3); weaker reflections are dropped because they're close to invisible. Paintings (14,100, split 10,000 / 2,000 / 2,000) and reflection photos (5,000) are split before blending, and every epoch draws new random reflections.

I wrote three versions of the generator, each after comparing the last one with my real photos. v1 is the plain blend, which looks like a faint double exposure. v2 adds a window shape, a silhouette, a tint, small hotspots and random darkening, since my photos are often dark. v3 copies my worst photos: a near-white doorway or lamp with a silhouette in front of it, and the rest of the image darkened the way a phone exposes for a bright light.

<p align="center">
  <img src="assets/synthetic_reflections.png" width="820" alt="A painting with the v2 and v3 synthetic reflections">
</p>

A logistic regression on seven colour statistics already gets 66.6% on the synthetic validation set (53.7% for guessing the majority class), so part of the fake reflection shows in the colours themselves. So every real test also has two simple baselines: that colour model, and the share of near-white pixels (a "bright-pixel baseline", since glare is often white).

## Real test photos: my own pieces and other people's

I photographed 21 framed pieces at home, 5 to 12 photos each, at different angles and in different light (134 photos). A pretrained zero-shot detector, OWL-ViT, finds the frame; a corner fit and a perspective warp straighten it; trimming 7% per side leaves the glass area the model scores. I checked every crop by eye, then rated each from 0 (unusable) through 1 (no glare) to 5 (severe), shuffled and with the piece name hidden. A rating of 3 or more counts as glare. Set 1 (9 pieces) was used to choose models; set 2 (12 other pieces, 6 of them without glass) was held out.

All my photos come from one phone, one home and one person, so I also built a test from Open Images: 600 random photos with a verified "Picture frame" label. Glare is rare in random photos, so CLIP ranked them by how much each looked like "a framed picture with glare", and I took 60 top glare picks, 20 top clean picks and 40 at random. CLIP only chose what I looked at; I rated every photo myself. 47 of the 118 crops were unusable (blurry, tiny, not framed art, or blocked), leaving 71 photos, 19 rated 3 or more.

## Model and transfer-learning setups

The model is a ResNet-50 pre-trained on ImageNet, with its 1,000-class output layer replaced by a new two-class layer (clean vs reflection). The glare score is logit(reflection) − logit(clean): one number per photo that can be thresholded for a retake decision or sorted for best-of-N. I trained a binary classifier rather than predicting severity because g isn't a good severity label: the same g is obvious on a dark painting and nearly invisible on a white one.

| Variant | What gets trained | Trainable parameters |
|---|---|---|
| frozen (feature extraction) | the new output layer | 4,098 |
| late_layers (fine-tuning) | layer3, layer4 and the output layer | 22,067,202 |
| unfrozen | everything | 23,512,130 |
| scratch | everything, from random weights | 23,512,130 |

Training used cross-entropy loss, Adam, learning rate 1e-3, batch size 32 and 3 epochs of 8,000 freshly generated 224x224 images. On real photos I measured AUC (glare vs no glare), Spearman correlation with my rating, within-piece pair accuracy (for two photos of a piece with different ratings, how often the less glary one scores lower), and the average rating of the best-of-N pick.

## Log of experiments and changes

| What I saw | What I did next |
|---|---|
| The first synthetic blend looked like a faint double exposure, nothing like my photos | Wrote a second generator (window, silhouette, hotspots, darkening), later a third for my worst photos |
| Colour statistics alone detect 66.6% of the synthetic reflections | Kept a colour baseline and a bright-pixel baseline for every real test |
| Good AUC on my first photo set, but weak severity ranking and a badly placed threshold | Lower learning rate, new generators, more epochs, other batch sizes, a second photo set |
| The first set had only 8 clean photos, and the model it chose did worse on the second set | Bootstrap intervals, a seed repeat to measure noise, a cut-off check |
| All my photos come from one phone and one home | Built a third test set from Open Images |
| Within a piece the order looked like darkest to brightest | Measured brightness against my ratings; tried brightness normalisation (no help) |
| Synthetic-only training transferred poorly to other people's photos | Trained a final layer, the last block and a ranking model on my rated photos |

In total I trained 13 models: the four setups above, plus a lower learning rate, the v2 generator, a v2 + v3 mix, 10 epochs, batch sizes 16 and 64, and a repeat with a different random seed.

## Checked against Karpathy's training recipe

Looking back, I checked the project against Andrej Karpathy's [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/), which lays out the order to train in: look at the data, build a simple end-to-end pipeline with baselines, overfit, regularize, tune, then squeeze out the rest. Most of the steps are here, and the gaps are listed as well.

| Stage | What this project did | Where | Gap |
|---|---|---|---|
| 1. Look at the data | Viewed paintings, reflections and every real crop by eye; put synthetic images next to my real photos, which led to the v2 and v3 generators | notebook §1.1, 4.1, 6.3, 10.5 | |
| 2. End-to-end pipeline and baselines | Fixed random seeds; a colour-statistics baseline (66.6% vs 53.7% for the majority class) and a bright-pixel baseline on every real test; a timing check before the full runs; a repeat with a different seed to measure noise (0.07 AUC) | §0, 4.2, 5.3, 9.5 | No check of the loss at initialisation (should be about ln 2 = 0.69 for two classes), and no test that the model can overfit one batch |
| 3. Overfit | Not reached on purpose: every epoch draws new reflections, so the network never sees the same image twice. Validation loss stays with training loss (chart below) | §5.5 | Never confirmed the model *can* memorise the data, which is the check that rules out pipeline bugs |
| 4. Regularize | The problem turned out to be the gap from synthetic to real photos, not overfitting. More realistic data (v2 and v3 generators) and a little real data (a new final layer trained on 128 rated photos) were the fixes | §3.1, 3.2, 11 | No weight decay, dropout or standard augmentation was tried |
| 5. Tune | One change at a time: learning rate (1e-3 vs 1e-4, the biggest gain), 3 vs 10 epochs, batch size 16, 32 and 64, frozen vs fine-tuned layers | §5.4, 9 | A small grid, with differences close to seed noise |
| 6. Squeeze | A ranking model on pairs of photos of the same piece gave the best best-of-N ordering | §11 | No ensembles or test-time augmentation |

<p align="center">
  <img src="assets/training_curves.png" width="900" alt="Training and validation loss per epoch for the four setups">
</p>

The pretrained setups reach a much lower loss than training from scratch, and validation loss tracks training loss in every run, except a small rise in the third epoch of the layer3/layer4 run. The synthetic task is learned well, so the weak results on other people's photos come from how different real glare looks, not from overfitting.

## Results on real photos

- Pre-training and fine-tuning both matter: training from scratch is worst on my held-out pieces (AUC 0.24), and a new output layer on fixed ImageNet features is also below chance (0.40).
- A lower learning rate helped: every model trained at 1e-4 scores 0.79 to 0.92 on my held-out pieces, against 0.24 to 0.80 at 1e-3. Ten epochs gave the best ranking within a piece (pair accuracy 0.73; best-of-N pick 2.17, against 2.87 for a random pick and 2.00 at best).
- The model I chose in advance wasn't the best one. My first photo set had only 8 clean photos, too few to choose on, and run-to-run noise (0.07 AUC between two seeds) is about as big as most of the differences between experiments.
- None of it transfers well to other people's photos. On the Open Images set every model trained only on synthetic data is near chance (AUC 0.50 to 0.66), and counting near-white pixels does about as well (0.67). Image quality doesn't explain it, since AUC is no better on the larger frames or where the frame detector was more confident.

<p align="center">
  <img src="assets/results.png" width="900" alt="AUC with and without real data">
</p>

## Is the model just reading brightness?

I kept coming back to this. Within a piece, the model's order often went from darkest to brightest photo: two photos of the jazz poster with similarly strong reflections ended up far apart because one was simply a darker capture. So within each piece I compared how closely the score follows the crop's brightness and how closely it follows my rating:

| Within-piece Spearman | Score vs brightness | Score vs my rating | vs my rating, brightness removed |
|---|---|---|---|
| My own ratings | +0.50 | | |
| late_layers (chosen in advance) | +0.36 | +0.11 | −0.13 |
| lr 1e-4, 10 epochs | +0.51 | +0.28 | +0.09 |
| bright-pixel baseline | +0.42 | +0.55 | +0.32 |

My own ratings follow brightness too: a reflection adds light, so brighter captures of a piece do tend to have more glare, and the two are hard to separate. The models follow brightness about as much as I do, but once brightness is removed they add almost nothing, while the bright-pixel share still does. The model ranks by overall brightness and haze and misses local cues, like a lamp reflected in a photo the phone darkened. Scaling every crop to the same brightness before scoring didn't help, so a fix would have to come from training.

## Where the model looks (Grad-CAM)

Grad-CAM shows which parts of the image push the glare score up. On the jazz poster it lands on the edge of the reflected light streak. On the piano poster it sits below the white glare rather than on it. In a photo I rated 2, it lights up on the white flower petals; that piece has a metallic gold and silver leaf background and gets the highest scores of any piece, even though I rated it close to no glare.

<p align="center">
  <img src="assets/gradcam.png" width="820" alt="Grad-CAM on four of my photos">
</p>

## Adding a little real data

Since the training data looked like the limit, after the main run I trained on my rated photos (my first set → tested on my second; both my sets → tested on other people's photos), with settings fixed in advance and every result kept.

- A new final layer trained on my photos raised the AUC on other people's photos for every synthetic-trained network, from 0.61 to 0.74 for the 10-epoch model (only 19 glare photos in that set, so not yet conclusive).
- Fine-tuning the last block as well gave 0.69, no better than the new layer alone, which makes sense with 128 photos.
- Starting from plain ImageNet instead was much worse on my held-out pieces (0.33), so the synthetic training made the features useful.
- Eight hand-made features (brightness, contrast, hotspot statistics) trained on my ratings did about as well on other people's photos (0.72), but much worse on my own pieces (0.71 against 0.90).
- A ranking model trained on pairs of photos of the same piece gave the best ordering on pieces it hadn't seen (pair accuracy up to 0.75, against 0.67), and picking the best shot depends on that ordering.

## Main takeaway

The biggest gap is between synthetic and real reflections. The synthetic ones cover the whole image and only add light, while real glare and reflections include local hotspots, haze, silhouettes, camera flash and the phone's own exposure changes. A model trained on the synthetic ones learns "brighter and hazier means glare", which is why it ranks by brightness and why it is near chance on other people's photos. The more realistic v2 and v3 generators didn't change that, but training only the final layer on 128 of my rated photos closed part of the gap (0.61 to 0.74 on other people's photos).

## Limitations

The real photo sets are small: one home, one kind of phone and one rater, with no re-rating to check my consistency. The score also leans on brightness and on the artwork itself, so pale or metallic work can read as glare and glare on dark captures gets missed.

## Next steps

- More realistic synthetic glare: local highlights and the darkening a phone applies around a bright light.
- A few hundred rated photos from different people and phones, and fine-tuning on them.
- A pair-ranking model for picking the best of several shots.
- A check for whether there is glass at all before scoring.
- Then glare removal for the app.

## Repository

| | |
|---|---|
| `glare_check.ipynb` | The full project, run top to bottom with outputs |
| `predict.py` | Score or rank your own photos with the trained model |
| `scripts/` | Laptop training, building the Open Images set, and the real-data follow-up experiments; see [`scripts/README.md`](scripts/README.md) |
| `results/` | Scores and result tables |
| `assets/` | Images in this README |

### Data

WikiArt (Hugging Face `huggan/wikiart`, non-commercial research use) and COCO val2017 are downloaded by the notebook and not redistributed here. Open Images photos are referenced by ID. My original photos are not included; some of them appear in the notebook outputs and in this README. The trained weights are in the [v1.0 release](https://github.com/mileskv2/glare-check/releases/tag/v1.0).

## References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Minderer, M., et al. (2022). Simple open-vocabulary object detection with vision transformers (OWL-ViT). *ECCV*.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *ECCV*.
- Kuznetsova, A., et al. (2020). The Open Images Dataset V4. *IJCV*.
- huggan. WikiArt dataset, Hugging Face (`huggan/wikiart`).
- Wan, R., et al. (2017). Benchmarking single-image reflection removal algorithms (SIR2). *ICCV*.
- Zhu, Y., et al. (2024). Revisiting single image reflection removal in the wild. *CVPR*.

## License

The code is MIT-licensed (see [LICENSE](LICENSE)). The datasets keep their own licences, and the trained weights inherit WikiArt's non-commercial research-use terms.

**Built for** MGSC 673 (Deep Learning) at McGill. I used Claude (Anthropic) as a coding and writing assistant; the problem, the photos, the ratings and the decisions are mine.
