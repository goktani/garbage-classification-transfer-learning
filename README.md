# ♻️ Garbage Classification with Transfer Learning

Fine-tuning a pretrained **EfficientNetV2-S** to classify household waste into **10 categories**, reaching **97.2% test accuracy** and **0.967 macro-F1**.

The whole pipeline (data caching, GPU augmentation, two-stage fine-tuning, evaluation, inference) lives in a single notebook that runs on a free Kaggle GPU.

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/goktani/garbage-classification-efficientnetv2-s-97-2)

| | |
|---|---|
| **Task** | 10-class image classification |
| **Model** | EfficientNetV2-S (`timm`, ImageNet-pretrained) |
| **Input size** | 384 × 384 |
| **Test accuracy** | **97.23%** |
| **Test macro-F1** | **0.9671** |

---

## 📦 Dataset

[Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) by `sumn2u`, a 10-class household garbage image dataset featured in the paper *"Managing Household Waste Through Transfer Learning"*.

**Classes:** `battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`

The dataset ships in three versions: `original`, `standardized_256` and `standardized_384`. This project uses **`standardized_384`**.

- **Split:** stratified 70% train / 15% validation / 15% test (seed 42). The test set (1,839 images) is used only once, for the final evaluation.
- **Imbalance:** `trash` is the rarest class, `clothes` and `glass` the largest. This is handled with class-weighted loss.

> The dataset is not included in this repository. Add it to a Kaggle notebook via **Add Input**, or download it from Kaggle: [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2).

---

## 🧠 Approach

1. **Transfer learning:** start from ImageNet weights instead of training a CNN from scratch.
2. **Two-stage training**
   - *Stage 1 (3 epochs, lr 1e-3):* backbone frozen, only the new classification head is trained.
   - *Stage 2 (15 epochs, lr 1e-4):* all layers unfrozen and fine-tuned with a cosine learning-rate schedule.
3. **Imbalance handling:** class-weighted cross-entropy + label smoothing (0.1).
4. **Optimizer:** AdamW (weight decay 1e-2), mixed precision (AMP).
5. **Model selection:** best checkpoint chosen by **validation macro-F1** (fairer than accuracy on imbalanced data).

### ⚡ Fast training pipeline

On Kaggle (only ~4 CPU cores) a classic `DataLoader` with PIL augmentations left the GPUs idle. To fix this:

- All images are decoded **once** and cached in RAM as `uint8` tensors.
- Augmentation runs **on the GPU** per batch: random zoom/crop, rotation (±15°), horizontal flip, brightness/contrast jitter.
- `DataParallel` is used automatically when 2 GPUs (Kaggle T4 ×2) are available.

---

## 📊 Results (test set, 1,839 images)

```
Test accuracy : 0.9723
Test macro-F1 : 0.9671

              precision    recall  f1-score   support

     battery     0.9912    0.9912    0.9912       113
  biological     0.9904    0.9810    0.9856       105
   cardboard     0.9809    0.9716    0.9762       211
     clothes     0.9930    1.0000    0.9965       284
       glass     0.9805    0.9617    0.9710       261
       metal     0.9379    0.9714    0.9544       140
       paper     0.9608    0.9800    0.9703       200
     plastic     0.9610    0.9250    0.9427       240
       shoes     0.9954    0.9954    0.9954       217
       trash     0.8514    0.9265    0.8873        68

    accuracy                         0.9723      1839
   macro avg     0.9642    0.9704    0.9671      1839
weighted avg     0.9727    0.9723    0.9724      1839
```

**Observations**

- `clothes`, `shoes` and `battery` are almost perfectly classified (F1 ≥ 0.99).
- `trash` is the hardest class (F1 0.887): it is the smallest class and visually very diverse.
- `plastic` has the lowest recall (0.925); it is mostly confused with visually similar materials such as glass and metal (see the confusion matrix in the notebook).

---

## 🧩 Pretrained Weights

The fine-tuned weights are included in this repository as **`best_model.pt`** (a PyTorch `state_dict` of `tf_efficientnetv2_s`, the checkpoint with the best validation macro-F1). You can use it for inference without retraining.

> **Class order** (alphabetical, index 0 → 9):
> `battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash`

### Quick inference

```python
import torch, timm
from PIL import Image
from torchvision import transforms

CLASSES = ["battery", "biological", "cardboard", "clothes", "glass",
           "metal", "paper", "plastic", "shoes", "trash"]
IMG_SIZE = 384
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Build the architecture and load the weights
model = timm.create_model("tf_efficientnetv2_s", pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(torch.load("best_model.pt", map_location=device))
model.to(device).eval()

# 2) Same preprocessing as validation/test (ImageNet normalization)
tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# 3) Predict
img = Image.open("example.jpg").convert("RGB")
with torch.no_grad():
    probs = model(tf(img).unsqueeze(0).to(device)).softmax(1)[0].cpu()

top = probs.topk(3)
for score, idx in zip(top.values, top.indices):
    print(f"{CLASSES[idx]:<12} {score:.3f}")
```

> The weights were trained with `img_size = 384`. If the file is checked in without Git LFS, note that it is roughly 80 MB (GitHub's hard limit is 100 MB per file); for larger models use [Git LFS](https://git-lfs.com/) or GitHub Releases.

---

## 📁 Repository Structure

```
.
├── garbage-classification-efficientnetv2.ipynb   # full training & evaluation pipeline
├── best_model.pt                                  # fine-tuned EfficientNetV2-S weights
└── README.md
```

---

## 🚀 How to run

### On Kaggle (recommended)

1. Open the [Kaggle notebook](https://www.kaggle.com/code/goktani/garbage-classification-efficientnetv2-s-97-2) and click **Copy & Edit**, or import `garbage-classification-efficientnetv2.ipynb` into Kaggle (*File → Import Notebook*).
2. Add the dataset with **Add Input**.
3. Set *Settings → Accelerator → GPU* (T4 ×2 or P100).
4. Run all cells. The dataset path is found automatically.

For a quick experiment, set in the config cell:

```python
folder   = "standardized_256"
img_size = 256
```

### Locally

```bash
pip install torch torchvision timm scikit-learn pandas matplotlib seaborn pillow
```

Then change `find_data_root(...)` and `out_dir` in the notebook to point to your local dataset and output folders.

---

## 🔧 Configuration

All hyperparameters are in the `CFG` class at the top of the notebook:

| Parameter | Default | Description |
|---|---|---|
| `folder` | `standardized_384` | Dataset version to use |
| `img_size` | `384` | Input resolution |
| `model_name` | `tf_efficientnetv2_s` | Any `timm` model (`convnext_tiny`, `resnet50`, ...) |
| `batch_size` | `32` | Per GPU |
| `epochs_head` / `epochs_ft` | `3` / `15` | Stage 1 / Stage 2 epochs |
| `lr_head` / `lr_ft` | `1e-3` / `1e-4` | Learning rates |
| `label_smooth` | `0.1` | Label smoothing |

---

## ⚠️ Limitations

- No near-duplicate removal was performed. Very similar images falling into both train and test may make the scores slightly optimistic.
- Results are measured on the dataset's own distribution; performance on real-world phone photos (different backgrounds, lighting, mixed objects) is likely lower.
- Only a single run/seed was evaluated.

## 🔭 Possible improvements

- Compare other backbones (ConvNeXt-Tiny, Swin-T, ViT-B).
- Perceptual-hash deduplication before splitting.
- Test-time augmentation, MixUp/CutMix, weight EMA.
- Export to ONNX / TorchScript, or use MobileNetV3 for mobile deployment.
- Evaluate on a self-collected real-world test set.

---

## 📚 Reference

- Dataset: [sumn2u/garbage-classification-v2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)
- Kaggle notebook: [garbage-classification-efficientnetv2-s-97-2](https://www.kaggle.com/code/goktani/garbage-classification-efficientnetv2-s-97-2)
- Dataset paper: *Managing Household Waste Through Transfer Learning*
- Models: [`timm`](https://github.com/huggingface/pytorch-image-models)

---

## 👤 Author

**Göktan**

- Kaggle: [kaggle.com/goktani](https://www.kaggle.com/goktani)
- GitHub: [github.com/goktani](https://github.com/goktani/)
- LinkedIn: [linkedin.com/in/goktani](https://www.linkedin.com/in/goktani/)

If you find this useful, a ⭐ on the repo is appreciated!
