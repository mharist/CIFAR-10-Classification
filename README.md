# Effective Image Classification on CIFAR-10: Evaluating Feature Engineering vs. Convolutional Neural Networks

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.6+](https://img.shields.io/badge/tensorflow-2.6%2B-orange.svg)](https://tensorflow.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-green.svg)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-red.svg)](https://opencv.org/)
[![IEEE Format](https://img.shields.io/badge/Paper-IEEE%20Format-blue)](./latex_report/main1.tex)

---

## 📌 Project Overview
This repository contains a comprehensive benchmark study evaluating classical machine learning methods combined with various feature engineering pipelines against a deep Convolutional Neural Network (CNN) for image classification on the **CIFAR-10** dataset.

Using the CIFAR-10 dataset (60,000 RGB images across 10 classes), we evaluate how traditional classifiers (SVM, MLP, KNN, Logistic Regression, Naive Bayes) perform under different feature representations (Raw Intensity, PCA, HOG, Unsupervised Clustering, and SIFT + Bag of Visual Words) compared to a deep custom Residual CNN.

The findings demonstrate that while classical methods are heavily limited by complex backgrounds and color variations (peaking at **64.47%** accuracy with HOG + SVM), the deep learning CNN model natively learns spatial hierarchies, achieving an outstanding accuracy of **90.35%** and showing robust generalization on out-of-sample real-world images.

---

## 📁 Repository Structure
The project files are organized as follows:

```
├── .gitignore                       # Rules for files to ignore in Git commits
├── README.md                        # Project documentation (this file)
├── requirements.txt                 # List of python dependencies
├── data/
│   └── test_images/                 # Real-world test images for out-of-sample validation (1.1.jpg to 1.7.jpg)
├── models/
│   └── cifar10_cnn.keras            # The trained deep learning CNN model (33.6 MB)
├── notebooks/
│   ├── CIFAR_10_Classification.ipynb  # Interactive Jupyter Notebook for training/evaluations
│   └── Test_CIFAR.ipynb             # Notebook to run prediction on out-of-sample images
├── src/
│   └── cifar_10_classifier.py       # Consolidated production-ready Python script
└── latex_report/
    ├── main1.tex                    # LaTeX paper source code (IEEE Conference format)
    ├── CIFAR_10_Paper.pdf           # Complete academic report in PDF
    └── images/                      # Evaluation graphics used in the paper
        ├── image_84ea2c.png         # CNN Confusion Matrix
        ├── image_84e9d5.png         # CNN Test Grid Predictions
        ├── image_84e9b0.png         # Real-world Dog classification
        ├── image_8497f7.png         # Real-world Horse classification
        └── image_8497d7.png         # Real-world Car classification
```

---

## 📊 Dataset: CIFAR-10
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) is an established computer vision benchmark consisting of:
* **60,000** total images (50,000 training, 10,000 testing).
* **32x32** spatial resolution, three color channels (RGB).
* **10 balanced categories** (6,000 images per category).

The classes are:
1. `airplane` | 2. `automobile` | 3. `bird` | 4. `cat` | 5. `deer` | 6. `dog` | 7. `frog` | 8. `horse` | 9. `ship` | 10. `truck`

---

## 🛠️ Preprocessing & Feature Extraction
### Preprocessing
1. **Normalization:** Pixel values across all three channels are scaled to the range `[0, 1]` by dividing by `255.0` for gradient descent stability.
2. **Flattening:** For classical baseline models and PCA, the $32 \times 32 \times 3$ matrices are flattened into 1D arrays (3,072 features).

### Hand-Crafted Feature Pipelines
* **Raw Intensity (Baseline):** Flattened raw normalized pixels (3,072 dimensions).
* **Principal Component Analysis (PCA):** Dimension reduction retaining **90%** of variance (reducing features to 84 components).
* **Histogram of Oriented Gradients (HOG):** Gradient direction descriptors extracted using 8x8 pixel cells and 9 orientation bins (2x2 cell blocks, 324 dimensions).
* **Unsupervised Clustering:** MiniBatchKMeans (K=100) cluster distance profiles (100 dimensions).
* **SIFT + Bag of Visual Words (BoW):** Local SIFT keypoints clustered via MiniBatchKMeans to create a visual vocabulary of size 100, generating normalized histograms.

---

## 🔬 Experimental Results

### 1. Classical Feature Engineering Performance
The following table summarizes the test performance of the various classical classifiers under different feature representations:

| Feature & Classifier | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: Raw Intensity** | | | | |
| KNN | 33.98% | 43.04% | 33.98% | 32.60% |
| Logistic Regression | 38.71% | 38.42% | 38.71% | 38.51% |
| Naive Bayes | 29.76% | 31.12% | 29.76% | 27.55% |
| Neural Net (MLP) | **48.86%** | **48.37%** | **48.86%** | **48.43%** |
| SVM | 54.47% | 54.39% | 54.47% | 54.33% |
| **Feature Set: PCA** | | | | |
| KNN | 38.08% | 44.58% | 38.08% | 37.60% |
| Logistic Regression | 40.20% | 39.70% | 40.20% | 39.82% |
| Naive Bayes | 33.90% | 35.17% | 33.90% | 32.90% |
| Neural Net (MLP) | **53.92%** | **53.75%** | **53.92%** | **53.78%** |
| SVM | 54.03% | 53.96% | 54.03% | 53.88% |
| **Feature Set: HOG** | | | | |
| KNN | 51.98% | 55.86% | 51.98% | 51.42% |
| Logistic Regression | 54.13% | 53.73% | 54.13% | 53.79% |
| Naive Bayes | 45.80% | 46.64% | 45.80% | 45.35% |
| Neural Net (MLP) | 62.15% | 62.33% | 62.15% | 61.82% |
| SVM | **64.47%** | **64.32%** | **64.47%** | **64.33%** |
| **Feature Set: Clustering** | | | | |
| KNN | 30.14% | 30.40% | 30.14% | 29.78% |
| Logistic Regression | 40.54% | 40.26% | 40.54% | 40.19% |
| Naive Bayes | 23.39% | 22.99% | 23.39% | 20.80% |
| Neural Net (MLP) | 37.70% | 37.62% | 37.70% | 35.67% |
| SVM | **38.64%** | **37.77%** | **38.64%** | **37.59%** |
| **Feature Set: SIFT + BoW** | | | | |
| KNN | 19.31% | 19.54% | 19.31% | 18.40% |
| Logistic Regression | 25.06% | 24.47% | 25.06% | 24.50% |
| Naive Bayes | 24.08% | 23.88% | 24.08% | 22.45% |
| Neural Net (MLP) | **27.57%** | **26.97%** | **27.57%** | **26.61%** |
| SVM | 27.54% | 26.96% | 27.54% | 27.02% |

### 2. Deep Learning CNN Performance
A custom deep Residual Convolutional Neural Network (using batch normalization, residual learning, global average pooling, data augmentation, and dropout) achieved a test accuracy of **90.35%**.

#### Detailed Classification Report:
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| airplane | 0.9202 | 0.8990 | 0.9095 | 1000 |
| automobile | 0.9234 | 0.9650 | 0.9438 | 1000 |
| bird | 0.8758 | 0.9030 | 0.8892 | 1000 |
| cat | 0.7949 | 0.8410 | 0.8173 | 1000 |
| deer | 0.9005 | 0.8870 | 0.8937 | 1000 |
| dog | 0.9019 | 0.8180 | 0.8579 | 1000 |
| frog | 0.9101 | 0.9410 | 0.9253 | 1000 |
| horse | 0.9532 | 0.9160 | 0.9342 | 1000 |
| ship | 0.9454 | 0.9350 | 0.9402 | 1000 |
| truck | 0.9181 | 0.9300 | 0.9240 | 1000 |
| **Accuracy** | | | **90.35%** | **10000** |
| **Macro Avg** | **0.9043** | **0.9035** | **0.9035** | **10000** |

---

## 📈 Visualizations

### 1. Confusion Matrix
The confusion matrix shows that the deep learning model excels at recognizing artificial objects (e.g., Automobiles, Ships, Trucks, Airplanes) but faces challenges distinguishing between similar organic classes, specifically confusing `Cat` with `Dog` and `Bird` with `Deer`.

<p align="center">
  <img src="./latex_report/images/image_84ea2c.png" width="600" alt="CNN Confusion Matrix"/>
</p>

### 2. Sample Prediction Grid
Below is a grid representing random predictions from the CNN on the CIFAR-10 test dataset, proving high confidence output values:

<p align="center">
  <img src="./latex_report/images/image_84e9d5.png" width="800" alt="CNN Test Grid Predictions"/>
</p>

### 3. Out-of-Sample Real-World Validation
The model was tested against external, non-dataset images of animals and vehicles. The CNN successfully classified the items with high confidence:

<p align="center">
  <img src="./latex_report/images/image_84e9b0.png" width="260" alt="Real World Dog Classification"/>
  <img src="./latex_report/images/image_8497f7.png" width="260" alt="Real World Horse Classification"/>
  <img src="./latex_report/images/image_8497d7.png" width="260" alt="Real World Car Classification"/>
</p>

---

## 🚀 How to Run the Project

### Prerequisites
Make sure you have python (>= 3.8) installed. 

### 1. Clone the repository and navigate inside
```bash
git clone https://github.com/YOUR_USERNAME/CIFAR-10-Classification.git
cd CIFAR-10-Classification
```

### 2. Install Dependencies
Install all required libraries using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 3. Run the Training and Evaluation Pipeline
To train and test both classical machine learning and the CNN models:
```bash
python src/cifar_10_classifier.py
```

### 4. Test Out-of-Sample Images
To test the saved model (`models/cifar10_cnn.keras`) on custom images:
```bash
jupyter notebook notebooks/Test_CIFAR.ipynb
```

---

## 👥 Author
* **Muhammad Haris Tanwir**
* Department of Software Engineering, Air University, Islamabad, Pakistan
* Email: [muhammadharistanwir@gmail.com](mailto:muhammadharistanwir@gmail.com)

---

## 📄 References
Please refer to the complete report [CIFAR_10_Paper.pdf](./latex_report/CIFAR_10_Paper.pdf) for a list of all references and academic citations.
