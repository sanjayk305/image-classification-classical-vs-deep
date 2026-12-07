# Hand-Crafted vs Learned Features for Image Classification

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5c3ee8?style=flat) ![License](https://img.shields.io/badge/license-MIT-green)

How far can classical computer vision go before deep learning takes over? This project classifies 15 TinyImageNet classes (64×64 images) with five approaches. They range from a Bag-of-Visual-Words pipeline on SIFT/ORB descriptors, through an MLP and a CNN trained from scratch, to transfer learning with a pretrained ResNet18.

## Results

| Approach | Features | Test accuracy |
|---|---|---|
| BoW + ORB + linear SVM | hand-crafted (binary) | 7.3% |
| MLP on raw pixels | none, learned from scratch | 22.0% |
| BoW + SIFT + linear SVM | hand-crafted | 25.2% |
| Small CNN (5 conv layers) | learned from scratch | 61.1% |
| **ResNet18, ImageNet-pretrained, frozen backbone** | **transferred** | **75.5%** |

*Chance is 6.7% (15 classes, 100 test images each).*

<p align="center"><img src="figures/per_class_recall.png" width="62%" alt="Per-class recall heatmap for four approaches"></p>

## What the comparison shows

- **Architecture beats capacity.** The MLP has 6.4M parameters and still loses to SIFT. It recognises only a handful of classes and scores zero recall on five. The CNN has a third of the parameters and nearly triples the MLP's accuracy, because convolution builds in the locality and translation invariance that images have.
- **Transfer learning wins while training almost nothing.** With the ResNet18 backbone frozen, only the final 15-way layer (7,695 weights) is learned, and it beats every model trained end to end. ResNet is best or tied on 12 of 15 classes.
- **Classical features have a ceiling.** SIFT reaches nearly 4× chance, best on texture-rich classes like comic books (53%) and stopwatches (41%), but it can't encode what an object *is* at 64×64.

## Debugging a failure: why ORB scored near chance

The ORB pipeline predicted *lemon* for 88% of all test images. The cause turned out to be the image size, not ORB itself:

- ORB's defaults (`patchSize=31`, `edgeThreshold=31`) exclude a 31-pixel border, which on a 64×64 image leaves almost nothing to search.
- On sample images downscaled to 64×64, default ORB found **0–1 keypoints**, compared with 24–30 for SIFT.
- Images without descriptors become all-zero histograms, so most test images look the same to the SVM, and it falls back on one class.

**The fix:** `cv2.ORB_create(nfeatures=1000, edgeThreshold=5, patchSize=15)` finds roughly 230–330 keypoints per 64×64 image. ORB's descriptors are binary, so the vocabulary should also use Hamming distance rather than Euclidean k-means. Re-running with this fix is the next step.

## Notebooks

| Notebook | Contents |
|---|---|
| [`01_bag_of_visual_words.ipynb`](notebooks/01_bag_of_visual_words.ipynb) | SIFT/ORB extraction → 200-word MiniBatchKMeans vocabularies → BoW histograms → linear SVM, plus the ORB diagnosis |
| [`02_mlp_cnn_resnet.ipynb`](notebooks/02_mlp_cnn_resnet.ipynb) | MLP, CNN and ResNet18 with augmentation, LR scheduling, best-checkpoint selection and confusion matrices |

Both notebooks keep the outputs from their original CPU runs, so every number and confusion matrix can be read on GitHub.

## Run it

```bash
pip install -r requirements.txt
# put TinyImageNet100 in data/ (see data/README.md), then:
python scripts/make_subset.py
jupyter notebook notebooks/
```

## Limitations

- **Test sets differ slightly.** Notebook 1 tests on images 401–500 of each class's training folder, while notebook 2 uses the official validation folder. Both use 100 images per class from the same 15 classes, so the comparison is fair in scale but not image-for-image.
- **ResNet18 had a head start.** It was pretrained on ImageNet, the source of TinyImageNet, so part of its lead is prior knowledge.
- **One run per model.** No repeated seeds, so differences of a few points between classes shouldn't be over-read.
- Next steps: fine-tune the whole ResNet, add per-channel normalisation, and re-run ORB with the fix above.

---

Built by **Sanjay Krishnan** ([LinkedIn](https://www.linkedin.com/in/sanjay-krishnan-0613b944a/) · [GitHub](https://github.com/sanjayk305)) as part of the MSc Data Science & AI at Queen's University Belfast. MIT licensed.
