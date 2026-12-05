# Detecting glare in photos of framed art

I'm building an app where artists and collectors share their artwork on a scrollable "wall". Every photo I took of one of my own framed pieces looked bad in the app because of reflections in the glass. I tried a parallax approach and flash subtraction; neither removed glare reliably. So I decided the app at least needs a quality check that tells the user to retake a photo before it goes on their wall.

This project builds that check: a model that gives every capture a glare score, so the app can ask for a retake when the score is too high, or keep the lowest-scoring photo when the user takes several. The question is whether a model trained only on synthetic reflections can score real photos of framed art, and what the model is actually responding to.

![The task end to end](figures/fig_task_pipeline.png)

## What I did

- **Model:** ResNet-50 pre-trained on ImageNet with a new two-class layer (clean vs reflection), trained on 14,100 WikiArt paintings with COCO photos blended on top as fake reflections. Three versions of the reflection generator, each written after comparing the last one with my real photos.
- **Real test data:** 134 photos of 21 framed pieces I photographed at home, cropped to the glass with a zero-shot frame detector (OWL-ViT) and rated by hand from 0 to 5, plus 71 photos of framed pictures from Open Images.
- **Experiments:** 13 models (feature extraction vs fine-tuning vs from scratch, learning rate, epochs, batch size, generators, a seed repeat), bootstrap intervals, and then training on my own rated photos.

## How it developed

The project was iterative: each step responded to what the last one showed.

| What I saw | What I did next |
|---|---|
| The first synthetic blend looked like a faint double exposure, nothing like my photos | Wrote a second generator (window, silhouette, hotspots, darkening), later a third for my worst photos |
| Colour statistics alone detect 66.6% of the synthetic reflections | Kept a colour baseline and a bright-pixel baseline for every real test |
| Good AUC on my first photo set, but weak severity ranking and a badly placed threshold | Lower learning rate, new generators, more epochs, other batch sizes, a second photo set |
| The first set had only 8 clean photos, and the model it chose did worse on the second set | Bootstrap intervals, a seed repeat to measure noise, a cut-off check |
| All my photos come from one phone and one home | Built a third test set from Open Images |
| Within a piece the order looked like darkest to brightest | Measured brightness against my ratings; tried brightness normalisation (no help) |
| Synthetic-only training transferred poorly to other people's photos | Trained a final layer, the last block and a ranking model on my rated photos |

The darkness question was the one that kept coming back. In the jazz poster row below, two photos with similarly strong reflections end up far apart because one is simply a darker capture.

![Model order within a piece](figures/fig_best_of_n_own.png)

## What I found

- Fine-tuned pre-trained models separate glare from no glare on my own held-out pieces (AUC 0.77 for the model chosen in advance, up to 0.92 for later variants), but none transfer well to other people's photos (AUC 0.50 to 0.66), where counting near-white pixels does as well.
- Within a piece, the model mostly ranks photos by brightness. My own ratings follow brightness too (a reflection adds light), but once brightness is removed the model knows almost nothing more, so it misses local cues like a lamp reflected in a photo the phone darkened.
- Retraining only the final layer on my rated photos raised the AUC on other people's photos from 0.61 to 0.74. The gain appeared for every network I tried, but the test set is small, so it is promising rather than proven.

![Adding real data](figures/fig_real_data_next_step.png)

![Grad-CAM on my photos](figures/fig_gradcam_own.png)

## What's next

More realistic synthetic glare (local hotspots, the darkening a phone applies around a bright light), a few hundred rated photos from different people and phones, a pair-ranking model for picking the best shot, and then glare removal.

## Repository

| | |
|---|---|
| `glare_check.ipynb` | The full project, run top to bottom with outputs |
| `scripts/` | Laptop training (with pauses for a fanless MacBook Air), the Open Images set, and the real-data follow-up experiments |
| `results/` | Scores and result tables |
| `figures/` | Figures used here |

WikiArt and COCO are downloaded by the notebook and not redistributed here (WikiArt is for non-commercial research use). My original photos and the trained weights are not included (some photos appear in the notebook outputs and figures).

Built for MGSC 673 (Deep Learning) at McGill. I used Claude (Anthropic) as a coding and writing assistant; the problem, the photos, the ratings and the decisions are mine.
