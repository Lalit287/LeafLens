# LeafLens

LeafLens looks at a photo of a leaf and tells you which disease it might have. If it isn't confident, it says "Not sure" and shows its best guesses, clearly marked as guesses.

It covers 66 conditions across 19 plants. The model is a fine-tuned EfficientNet-B0 behind a small FastAPI web app that works in a phone browser.

<img src="docs/screenshot.jpg" width="300" alt="LeafLens naming apple scab, with a heatmap over the leaf">

## Why I made it

Most leaf disease models are trained on PlantVillage, where every leaf sits alone on a plain background. They score very well there. I trained one that way and it got 95% macro-F1 on lab photos, then 24% on real field photos.

The project is about closing that gap, and about getting the app to admit when it doesn't know.

## Running it

You need Python 3.13 or newer. The trained model is in the repo, so there is nothing to train first.

```bash
git clone https://github.com/Lalit287/LeafLens.git
cd LeafLens
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000 and choose a photo. One leaf filling the middle of the frame works best, because the model only sees the centre square.

## Closing the gap

I started with tomato, potato and maize and changed one thing at a time. These are scores on 111 PlantDoc field photos kept aside for testing:

| Training data | Field macro-F1 | Field accuracy |
| --- | --- | --- |
| Lab photos only | 0.24 | 25% |
| + pasted backgrounds, blur, shadows | 0.31 | 34% |
| + some real field photos | 0.51 | 51% |

Real field photos helped the most. The test set is small, so the step from 0.24 to 0.31 could partly be luck. It was clearer on the 234 validation photos (0.15 to 0.31).

That first version is in `versions/v1_three_plants`.

## How good is the 19-plant model?

| Test photos | Accuracy |
| --- | --- |
| Field photos (PlantDoc, 236) | 63% |
| Lab photos (PlantVillage, 5,431) | 98% |
| Banana, cotton, mango, rice, sugarcane (1,310) | 96% |

Go by the 63%. The 96% is flattering, since those test photos come from the same collections as the training photos.

On field photos the app answers 134 of 236 and says "Not sure" to the rest. 106 of those 134 answers are right (79%). For tomato, potato and maize it's 41 of 61 (67%). I also tried 100 photos of things like dogs and trucks, and it wrongly named a disease for 7 of them.

## Things to know before trusting it

- It only knows the plants listed below. A leaf from anything else should get "Not sure", but I haven't measured how often that happens.
- 39 of the 66 conditions had no separate field photos to test on. The app warns you when it gives one of these.
- Blueberry, raspberry, soybean, squash and orange have a single condition each, so the app can name the plant but can't judge its health.
- It often confuses early and late blight on potato, and bacterial spot and septoria on tomato.

Please don't spray or pull out a crop because of this app. Ask someone who knows plants.

## Plants

Apple, banana, bell pepper, blueberry, cherry, cotton, grape, maize, mango, orange, peach, potato, raspberry, rice, soybean, squash, strawberry, sugarcane and tomato. The full list of conditions is under "Plants it knows" in the app.

## What's in the repo

```
app/        web page and API
src/        data cleaning, training, evaluation
models/     the trained model
results/    scores, confusion matrices, predictions
tests/      app tests (python -m pytest tests)
versions/   the first, three-plant version
```

The photos aren't included because they take up several GB.

## Training it yourself

Download the datasets below into `data/`. The folder names the code expects are in `src/common.py` and `src/farm.py`. Then:

```bash
.venv/bin/python src/prepare_data.py
.venv/bin/python src/field.py
.venv/bin/python src/train.py --model mixed --name plants19
.venv/bin/python src/evaluate.py --name plants19 --split val
.venv/bin/python src/calibrate.py --name plants19
```

Training took about 40 minutes on an M4 Pro MacBook. If it gets interrupted, run the same command with `--resume`.

Clean the data before you trust any score. PlantDoc had 16 training photos that were also in its test set, and 45 photos filed under two different diseases. `prepare_data.py` removes both from training, and keeps photos of the same leaf in one split where it can tell.

## Datasets

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)
- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (CC BY 4.0)
- [RiceLeafBD](https://data.mendeley.com/datasets/kx9rx8p2mz) (CC BY 4.0)
- [SAR-CLD-2024, cotton](https://data.mendeley.com/datasets/b3jy2p6k8w) (CC BY 4.0)
- [Sugarcane Leaf Disease Dataset](https://data.mendeley.com/datasets/9424skmnrk) (CC BY 4.0)
- [BananaLSD](https://data.mendeley.com/datasets/9tb7k297ff) (CC BY 4.0)
- [MangoLeafBD](https://data.mendeley.com/datasets/hxsnvwty3r) (CC BY-NC 3.0, so non-commercial use only)
- [Imagenette](https://github.com/fastai/imagenette), for the photos that aren't leaves

The model learned from the mango photos too, so don't use it in anything commercial.

## Still to do

- Try it on my own phone photos
- Build and test the Docker image (the `Dockerfile` is written but untested)
- Collect more field photos of tomato, potato and maize, where it struggles most
