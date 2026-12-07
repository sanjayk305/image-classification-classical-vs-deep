# Data

Images aren't committed. The project uses **TinyImageNet100**, a 100-class subset of
[Tiny ImageNet](https://www.kaggle.com/c/tiny-imagenet) (64×64 colour images, 500 training images per class),
as distributed for an MSc computer-vision module at Queen's University Belfast.

Expected layout:

```
data/TinyImageNet100/
  class_name.txt                 wnid → human-readable label
  <wnid>/images/*.JPEG           used by notebook 1 (first 400 train / next 100 test per class)
  train/<wnid>/*.JPEG            used by notebook 2
  val/<wnid>/*.JPEG
```

Notebook 2 trains on a 15-class copy made by:

```bash
python scripts/make_subset.py --source data/TinyImageNet100 --dest data/TinyImageNet15
```

The same 15 classes are used throughout (chosen with `random.sample`, seed 42):
frying pan, fur coat, kimono, lawn mower, lifeboat, maypole, picket fence, pole, potter's wheel,
stopwatch, viaduct, comic book, mashed potato, lemon, cliff.
