

````markdown
# AHDRNet: Attention-guided Network for Ghost-free HDR Imaging

[![Paper](https://img.shields.io/badge/Paper-CVPR_2019-blue)](http://openaccess.thecvf.com/content_CVPR_2019/papers/Yan_Attention-Guided_Network_for_Ghost-Free_High_Dynamic_Range_Imaging_CVPR_2019_paper.pdf)
[![Project](https://img.shields.io/badge/Project_Page-AHDRNet-green)](https://qingsenyangit.github.io/project/ahdr/)

**Authors:**  
Qingsen Yan\*, Dong Gong\*, Qinfeng Shi, Anton van den Hengel, Chunhua Shen, Ian Reid, Yanning Zhang.  
(\* Equal contribution)  

Published in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.

---

<p align="center">
  <img src="imgs/frame.jpg" width="90%">
</p>

---

## 🔧 Fine-Tuning on a Custom Dataset

This guide describes how to fine-tune **AHDRNet** on your own dataset using the provided script `finetune_and_track_ahdr.py`.  
The workflow includes:

- Data augmentation  
- Consistent image sizing  
- Comprehensive progress tracking  

✅ **No MATLAB or `.h5` preprocessing required.**

---

## 📦 Step 1: Environment Setup

It’s recommended to use a virtual environment to avoid dependency conflicts.

### a. Create and activate a virtual environment
```bash
# Create environment
python3 -m venv .venv

# Activate (Linux/macOS)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\activate
````

### b. Install dependencies

The original requirements are outdated. Use the following command for modern compatibility:

```bash
pip install torch torchvision opencv-python numpy pandas matplotlib tqdm lpips scikit-image
```

⚡ For best performance, a **CUDA-enabled GPU** is strongly recommended.

---

## 📂 Step 2: Data Preparation

Your dataset must follow this folder structure:

```
<your_dataset_root>/
├── train/
│   ├── scene_001/
│   │   ├── image_group_A/
│   │   │   ├── source/             # multiple LDR images
│   │   │   │   ├── exposure_1.jpg
│   │   │   │   ├── exposure_2.jpg
│   │   │   │   └── exposure_3.jpg
│   │   │   └── output/             # one ground truth HDR image
│   │   │       └── ground_truth.hdr
│   │   └── ...
│   └── scene_002/
│       └── ...
└── valid/
    ├── scene_101/
    │   └── ...
    └── ...
```

* **`source/`** → must contain at least 3 LDR images with different exposures.
* **`output/`** → must contain the single ground-truth HDR image (`.hdr` or `.exr`).

---

## 🚀 Step 3: Run Fine-Tuning

Once the dataset is ready, start training:

```bash
python finetune_and_track_ahdr.py \
    --dataset_dir /path/to/your_dataset_root \
    --output_dir ./my_finetuning_run \
    --pretrained_model ./trained-model/ahdr_model.pt \
    --img_size 512 \
    --epochs 100 \
    --batch_size 2 \
    --lr 1e-5
```

### Command-line Arguments

| Argument             | Description                                                                 |
| -------------------- | --------------------------------------------------------------------------- |
| `--dataset_dir`      | **(Required)** Root dataset folder (contains `train` and `valid`).          |
| `--output_dir`       | **(Required)** Directory to save logs, plots, checkpoints, results.         |
| `--pretrained_model` | Path to pretrained model weights. Default: `./trained-model/ahdr_model.pt`. |
| `--img_size`         | Resize images to this square dimension (e.g., `512`).                       |
| `--epochs`           | Number of training epochs. Default: `100`.                                  |
| `--batch_size`       | Number of image sets per batch. Reduce if GPU OOM.                          |
| `--lr`               | Learning rate. Suggested: `1e-5`.                                           |
| `--resume_from`      | (Optional) Path to checkpoint to resume training.                           |

---

## 📊 Step 4: Monitor Training & Results

The script saves detailed outputs in your `--output_dir`:

* **`training_log.csv`** → Loss & metrics (PSNR, SSIM, LPIPS) per epoch.
* **`training_curves.png`** → Plots of key metrics across training.
* **`checkpoints/`** → Saved models:

  * `checkpoint_latest.pth` → Most recent model.
  * `best_model.pth` → Best validation performance (recommended for inference).
* **`validation_previews/`** → Side-by-side previews of inputs, predictions, and ground-truth HDR images.

---

## 📖 Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{yan2019attention,
  title={Attention-guided Network for Ghost-free High Dynamic Range Imaging},
  author={Yan, Qingsen and Gong, Dong and Shi, Qinfeng and Hengel, Anton van den and Shen, Chunhua and Reid, Ian and Zhang, Yanning},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={1751--1760},
  year={2019}
}
```

---

## 🌟 Acknowledgements

Original work by [Qingsen Yan](https://qingsenyangit.github.io/) and collaborators.
This repo simplifies **fine-tuning on custom datasets** for modern workflows.

```

---

✅ This version fixes all the broken formatting and stray text in your current README.  
Do you also want me to add a **Quick Inference Guide** section so users can easily run inference with a trained model?
```
