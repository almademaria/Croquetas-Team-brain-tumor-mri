# Brain Tumor MRI Classification: Parameter-Efficient & Layer-Wise Adaptation
_Authors: Alma de Maria López; Erick Rodriguez-Manzaneque; Zhipeng Pei_

**Advanced Machine Learning (AML) Final Project**

This repository evaluates parameter-efficient and layer-wise adaptation strategies on a ResNet-18 backbone for multiclass **Brain Tumor MRI Classification**, alongside robustness testing against visual degradations.

## Adaptation Strategies & Experiments
1. **Exploratory Data Analysis & Deduplication:** Dataset inspection and duplicate image removal.
2. **Layer-wise Unfreezing:** Progressive (top-to-bottom) and isolated single-stage unfreezing of residual blocks.
3. **LoRA (Low-Rank Adaptation):** Convolutional LoRA weight re-parameterization across multiple ranks ($r \in \{1, 2, 4, 8, 16, 32\}$).
4. **Residual Bottleneck Adapters:** Lightweight adapter modules inserted into a frozen backbone.
5. **Robustness Evaluation:** Zero-shot corruption testing across synthetic visual degradations (Gaussian noise, blur, downsampling, JPEG compression, low contrast, random erasing).

---

## Repository Structure
```text
Croquetas-Team-brain-tumor-mri/
├── CODE/
│   ├── delete_duplicates.py    # Removes near-duplicate and train–test leaked MRI scans
│   ├── EDA.ipynb               # Exploratory Data Analysis and class distribution inspection
│   ├── code1.ipynb             # Experiment 1: Layer-wise Unfreezing (progressive & isolated)
│   ├── code2.ipynb             # Experiment 2: Convolutional LoRA (r ∈ {1, 2, 4, 8, 16, 32})
│   ├── code3.ipynb             # Experiment 3: Residual Bottleneck Adapters (rf ∈ {16, 8, 4, 2})
│   └── code4.ipynb             # Experiment 4: Robustness to visual corruptions & data scarcity
├── DATA/                       # Local dataset directory (excluded via .gitignore)
├── README.md                   # Project overview, EDA, methodology, and results
├── requirements.txt            # Python dependencies
└── .gitignore                  # Excludes DATA/, model weights, and cache files
```

## Exploratory Data Analysis & Deduplication

We use the **Brain Tumor MRI Dataset** (Kaggle), comprising grayscale axial MRI scans across four categories (*glioma*, *meningioma*, *pituitary*, and *no-tumor*), resized to $224 \times 224$ with standard normalization and evaluated across three random seeds. While the raw dataset appears balanced—with **1,400 training** and **400 test** images per class (**7,200 total**)—exploratory inspection revealed extensive **near-duplicate and mirrored/flipped images** both within the training set and leaked across the train–test split.

To eliminate data leakage, **2,972 duplicate images** were removed from the original 5,600 training samples (`CODES_FIXED/delete_duplicates.py`), leaving **2,628 unique scans** split into **2,234 training** and **394 validation** images while keeping the **1,600 test images** intact:

| Class | Original Train | Deduplicated Total | Final Train | Validation | Test |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Glioma** | 1,400 | 1,103 | 935 | 168 | 400 |
| **Meningioma** | 1,400 | 643 | 546 | 97 | 400 |
| **Pituitary** | 1,400 | 587 | 504 | 83 | 400 |
| **No-Tumor** | 1,400 | 295 | 249 | 46 | 400 |
| **Total** | **5,600** | **2,628** | **2,234** | **394** | **1,600** |

Because deduplication introduces strong class imbalance—retaining 1,103 *glioma* scans versus only 295 *no-tumor* scans—we evaluate all models using **Macro-F1** (without class weights) so each category receives equal weight. Despite having the fewest samples, *no-tumor* (**0.99** recall) and *pituitary* (**0.95** recall) remain easily separable, whereas *glioma* (**0.77**) and *meningioma* (**0.83**) are the hardest classes to distinguish (e.g., with LoRA $r = 4$).


## Results & Conclusions

Evaluated via **Test Macro-F1** (averaged across three random seeds) on the 4-class Brain Tumor MRI dataset, our experiments show that most of ResNet-18's parameters are redundant for clean-scan adaptation. While freezing the backbone caps performance at **0.781 Macro-F1**, unfreezing `layer3` in isolation reaches **0.901**—coming within 0.011 of **Full Fine-Tuning** (**0.912**) with **81% fewer parameters** and outperforming `layer4` alone (**0.886**) with 4× fewer weights, confirming that mid-to-deep structural features drive domain transfer. Both PEFT methods match Full Fine-Tuning within seed variation ($\pm 0.011$) at a fraction of the parameter budget: **Residual Bottleneck Adapters** reach **0.880** at reduction factor 16 (0.79% of parameters, proving most efficient in the ultra-low parameter regime) and **0.905** at reduction factor 2 (5.9%), while **Convolutional LoRA** scales from **0.855** ($r=1$, 0.34%) to **0.909** ($r=32$, 9.3%). Finally, stress-testing reveals a clear trade-off: under **zero-shot visual corruptions**, parameter-constrained models outperform Full Fine-Tuning (**0.631** for LoRA and **0.621** for Adapters vs. **0.585**, notably resisting Gaussian noise at **0.41** vs. **0.19**), whereas Full Fine-Tuning (**0.881**) and `layer4..3` (**0.863**) regain the lead under **corruption-aware training** and **data scarcity** (25%–50% training data), showing that PEFT acts as an implicit regularizer against unseen degradations rather than limited sample sizes.
