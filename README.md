# 🌾 Agritech Plant-Parasitic Nematode Classifier

An end-to-end deep learning computer vision pipeline designed to automate the classification of **7 distinct genera of plant-parasitic nematodes** from multi-level objective microscopy imagery. This system transitions a complex, manual diagnostic check into an automated, production-grade software utility.

## 📌 Project Overview & Impact
In modern agriculture, plant-parasitic nematodes cause billions of dollars in crop damage annually. Manual identification under a microscope requires highly specialized nematologists and hours of manual verification. 

This project solves this bottleneck by providing:
* A **scale-invariant data pipeline** merging multi-magnification microscope scans ($x10$, $x20$, $x40$).
* A **Fine-Tuned ResNet-50 Convolutional Neural Network** optimized via differential learning rates.
* An **interactive Streamlit Web Dashboard** enabling drag-and-drop diagnostic inference for field deployment.

---

## ⚙️ System Architecture & Machine Learning Engineering

### 1. Data Processing Pipeline (`preprocess.py`)
* **Scale Invariance:** Images from different microscope objectives were pooled together into unified genus sets, forcing the model to recognize core anatomical structures rather than zoom depth.
* **Dimensional Consistency:** Downsampled high-resolution micrograph captures safely to $224 \times 224$ pixels using `cv2.INTER_AREA` interpolation to fit state-of-the-art CNN input dimensions without overloading compute memory.
* **Orientation Invariance:** Deployed severe **180° random rotational augmentations** to handle the arbitrary positioning of organisms on physical slides.

### 2. Optimization Strategy (`train.ipynb`)
To push the network past baseline performance limitations, the training engine utilizes:
* **Differential Learning Rates:** Unfroze ResNet's `layer4` block to learn subtle cellular details at a highly conservative pace ($10^{-5}$), while the custom classification head trained at a standard pace ($10^{-4}$).
* **Class-Weighted Cross-Entropy:** Mitigated the severe 1:3 dataset class imbalance by penalizing the loss function based on inverse sample frequencies.
* **Dynamic Learning Rate Decay (`ReduceLROnPlateau`):** Automatically scales down optimization adjustments by half when validation metrics stall, smoothly navigating to the global minimum.
* **Early Stopping:** Integrated a patience constraint of 5 epochs tracking validation loss to halt training automatically at the absolute peak of generalization accuracy, fully shielding the network from overfitting.

---

## 📂 Repository Structure
```text
├── data/
│   ├── raw/                 # Unzipped multi-level objective dataset (x10, x20, x40)
│   └── processed/           # Automated stratified splits (train, val, test)
├── models/
│   └── best_nematode_model.pth # Preserved optimal state weights
├── .gitignore               # Shields data & weights from tracking
├── app.py                   # Streamlit Frontend UI Application
├── preprocess.py            # Dataset extraction and multi-folder train/test splitter
├── requirements.txt         # Package dependencies file
└── train.ipynb              # Production-grade PyTorch Deep Learning Pipeline