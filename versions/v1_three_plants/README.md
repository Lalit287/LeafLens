---
title: Leaf Disease Detector
sdk: docker
app_port: 7860
---

# Leaf disease detector

Names 15 conditions of tomato, potato and maize leaves from a phone photo, and says "not sure" when it is unsure.

This is a learning project, not an agronomic diagnosis tool. Ask an agriculture expert before treating a crop.

## Results

Test photos were used once, after every choice had been fixed on validation photos. Scores cover the 13 classes found in both datasets.

| Model | Lab macro-F1 | Field macro-F1 (95% interval) | Field accuracy |
| --- | --- | --- | --- |
| A. Lab photos only | 0.952 | 0.236 (0.16-0.30) | 25% |
| B. A + new backgrounds and field-style augmentation | 0.962 | 0.314 (0.23-0.39) | 34% |
| C. B + PlantDoc training photos | 0.949 | **0.506** (0.42-0.59) | 51% |

Lab is PlantVillage (1,979 photos). Field is PlantDoc (111 photos).

- C is clearly better than A. The intervals for A and B overlap on the test set, so B's gain is not certain there. On the 234 validation photos it was clear: 0.15 for A, 0.31 for B, 0.56 for C.
- The lab-to-field gap fell from 0.72 to 0.44. It is still large.

### Saying "not sure" (model C)

| Photos | Result |
| --- | --- |
| Field test photos | Answers 29 of 111, and 23 of those 29 are right (79%) |
| Everyday non-leaf photos | Refuses 99 of 100 |
| Leaves of crops it was never taught | Refuses 112 of 125 |

The threshold (0.756) was set to give 85% accuracy on validation photos. The test result is lower, and 29 photos is too few to be precise. The price is that about 3 in 4 field photos get "not sure".
Temperature scaling (T = 2.80) cut the calibration error on test photos from 0.33 to 0.08.

### What goes wrong

- Look-alike diseases: early and late blight, bacterial spot and septoria, maize grey leaf spot and leaf blight.
- Healthy leaves of other crops are the main false answers. 11 of the 13 were called a healthy tomato leaf.
- Heatmaps mostly sit on the leaf, including when the answer is wrong. See `results/heatmaps_right.jpg` and `results/heatmaps_wrong.jpg`.

## Data

| Source | Use |
| --- | --- |
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | Training, validation and lab test |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | Training portion for C, validation, field test |
| [Imagenette](https://github.com/fastai/imagenette) | Non-leaf photos, to check rejection only |

Check each dataset's licence before publishing or reusing this work.

What cleaning found and did:

- 14 PlantDoc training photos were also in its test set. They were removed from training.
- 43 PlantDoc training photos were copies filed under two different diseases. They were removed.
- 10 of those 14 test matches carried a different label in the training folder, so some test labels are disputed. The test set was left unchanged.
- Photos of the same PlantVillage leaf stay in one split, using the dataset's leaf numbers where they exist. Elsewhere, nearby camera frame numbers are kept together, which is an estimate.
- Backgrounds for B and C come from PlantDoc photos of other crops. No labels were used, but B has therefore seen PlantDoc-style scenery.
- PlantDoc has no healthy potato or maize leaves, so those two classes are trained but have no field score.

## Run the app

```bash
.venv/bin/python -m uvicorn app.main:app --port 8000
```

Then open http://localhost:8000. On a new machine, first run `python3 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`.

## Repeat the experiment

```bash
.venv/bin/python src/prepare_data.py                      # clean and split
.venv/bin/python src/field.py                             # list backgrounds, make sample sheet
.venv/bin/python src/train.py --model baseline            # A (then: augmented, mixed)
.venv/bin/python src/evaluate.py --name baseline --split val
.venv/bin/python src/calibrate.py --name mixed            # temperature and threshold
.venv/bin/python src/check_rejection.py --split val
.venv/bin/python src/error_analysis.py
.venv/bin/python -m pytest tests
```

Add `--split test` or `--final` only for final numbers. An interrupted training run continues with `--resume`.
The datasets belong in `data/plantvillage`, `data/plantdoc` and `data/nonleaf_raw/imagenette2-160`.
Training is EfficientNet-B0 at 224 px, 2 epochs for the last layer then 10 for the whole network, with the same steps for every model. Each model is scored after its last epoch. One seed was run per model.

## Put it online

The `Dockerfile` serves the app on port 7860, and the block at the top of this file is the setup Hugging Face Spaces expects. The image has not been built yet, because Docker was not available on the development machine.

## Limits

- One training run per model and a small field test set, so expect the numbers to move.
- Not yet tried on our own phone photos.
- It reads the centre square of a photo, so the leaf should be in the middle.
