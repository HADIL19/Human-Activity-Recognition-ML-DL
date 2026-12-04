# Human Activity Recognition on Shimmer Accelerometer Data

A Machine Learning and Deep Learning project for recognizing **seven human activities** from Shimmer accelerometer recordings.

The project explores time-series preprocessing, statistical feature extraction, classical machine learning, signal-to-image transformations, data augmentation, and CNN-based transfer learning.

It compares traditional ML algorithms with deep learning architectures and provides interactive Streamlit interfaces for data exploration, model training, visualization, and activity prediction.

## Project Overview

The project is organized into three main tasks:

| Task | Focus | Main Methods |
|---|---|---|
| Task 1 | Data exploration and preprocessing | Shimmer signals, visualization, windowing |
| Task 2 | Classical machine learning | KNN, SVM, Decision Trees, feature extraction |
| Task 3 | Deep learning and transfer learning | GAF, CWT, VGG16, ResNet18, data augmentation |

## Activities

The system recognizes seven activities:

- Fall
- Jump
- Lay
- Run
- Sit
- Stand
- Walk

![All seven activities](figures/all_7_activities.png)

## Task 1 — Data Exploration and Preprocessing

The first task focuses on understanding and preparing the Shimmer accelerometer dataset.

Main activities:
- Loading and inspecting MATLAB recordings.
- Exploring accelerometer signals along the X, Y, and Z axes.
- Visualizing activity patterns.
- Segmenting continuous recordings into fixed-length windows.
- Preparing data for subsequent feature extraction and classification.

The dataset contains seven MATLAB files, one for each activity.

| Activity | Samples | 128-sample Windows | Segments |
|---|---:|---:|---:|
| Fall | 6,016 | 47 | 13 |
| Jump | 18,304 | 143 | 12 |
| Lay | 42,240 | 330 | 12 |
| Run | 36,992 | 289 | 13 |
| Sit | 44,032 | 344 | 10 |
| Stand | 52,480 | 410 | 16 |
| Walk | 45,696 | 357 | 13 |
| **Total** | **245,760** | **1,920** | **89** |

Each recording contains an 11-column numeric matrix named `data`. The baseline uses the timestamp and three accelerometer axes; the remaining seven sensor channels are excluded.

## Task 2 — Classical Machine Learning

The second task implements a classical machine learning pipeline for human activity recognition.

### Feature Extraction

The recordings are divided into non-overlapping windows of 128 samples.

For each window, 12 statistical features are extracted:

- X-axis: maximum, minimum, mean, standard deviation.
- Y-axis: maximum, minimum, mean, standard deviation.
- Z-axis: maximum, minimum, mean, standard deviation.

Standard deviation uses `ddof=1`.

### Classification Algorithms

Three algorithms are investigated:

- **K-Nearest Neighbors (KNN):** neighbor selection, distance weighting, and distance metrics.
- **Support Vector Machine (SVM):** RBF and linear kernels, with hyperparameter tuning.
- **Decision Tree:** split criterion, maximum depth, and minimum split/leaf sizes.

Hyperparameter optimization uses five-fold cross-validation and balanced accuracy.

### Evaluation Protocol

**Random Window Split:**

- 10 stratified train/test splits.
- 75% training and 25% testing.
- Random seeds starting at 42.
- Five-fold cross-validation for hyperparameter tuning.

Imputation and scaling, where applicable, are fitted within training pipelines to avoid test-data leakage.

### Classical ML Results

Mean scores over 10 runs:

| Model | Accuracy | Balanced Accuracy | MCC |
|---|---:|---:|---:|
| KNN | 0.962 | 0.930 | 0.955 |
| Decision Tree | 0.930 | 0.917 | 0.916 |
| SVM | 0.884 | 0.894 | 0.861 |

The results show that KNN achieved the highest accuracy and MCC among the evaluated classical ML models.

## Task 3 — Deep Learning and Transfer Learning

The third task investigates representing accelerometer time-series data as images and applying convolutional neural networks through transfer learning.

### Signal-to-Image Transformations

Different image representations are explored:

- **Gramian Angular Fields (GAF):** converts time-series information into two-dimensional representations.
- **Magnitude RGB-GAF:** represents acceleration magnitude using RGB GAF channels.
- **XYZ GAF:** represents the X, Y, and Z accelerometer axes.
- **Continuous Wavelet Transform (CWT):** produces time-frequency scalogram representations.

![Signal-to-image transformations](figures/task3_signal_to_image.png)

### Data Augmentation

Training data augmentation is applied to improve model generalization.

The implemented transformations include:
- Amplitude scaling.
- Gaussian noise addition.

Augmentation is applied to training data only, without modifying validation or test data.

### Transfer Learning Architectures

Two pre-trained CNN architectures are investigated:

- **VGG16**
- **ResNet18**

The experiments explore:
- Feature extraction using pre-trained networks.
- Classifier-head adaptation.
- Fine-tuning.

The models are implemented using PyTorch and Torchvision.

### Experimental Evaluation

The experiments compare:
- Different image representations.
- Different CNN architectures.
- Feature extraction and fine-tuning configurations.
- Repeated experimental runs.
- Accuracy, balanced accuracy, macro F1-score, and Matthews Correlation Coefficient (MCC).

### Deep Learning Results

Mean scores over 10 runs for selected configurations:

| Model | Representation | Accuracy | Balanced Accuracy | Macro F1 | MCC |
|---|---|---:|---:|---:|---:|
| VGG16 | XYZ GAF | 0.812 | 0.837 | 0.834 | 0.775 |
| ResNet18 | XYZ GAF | 0.807 | 0.841 | 0.839 | 0.768 |

The classical ML experiments achieved higher overall performance than the tested transfer-learning configurations.

The XYZ GAF representation performed better than the magnitude RGB-GAF representation in the tested comparisons. Fine-tuning also generally improved the XYZ GAF configurations.

### Model Comparison

| Model | Accuracy | Balanced Accuracy | MCC |
|---|---:|---:|---:|
| KNN | 0.962 | 0.930 | 0.954 |
| Decision Tree | 0.930 | 0.917 | 0.916 |
| SVM | 0.884 | 0.894 | 0.861 |
| VGG16 — XYZ GAF | 0.812 | 0.837 | 0.775 |
| ResNet18 — XYZ GAF | 0.807 | 0.841 | 0.768 |

These results suggest that classical models using statistical features are particularly effective for this dataset. The deep learning experiments provide an additional investigation into image-based representations and transfer learning.

![Task 3 confusion matrix](figures/task3_confusion_matrix.png)

![MCC comparison](figures/task3_mcc_comparison.png)

## Dataset Limitations

- Raw recordings are not included in this repository.
- Recording segments are inferred from timestamp resets.
- Subject and session identities are unavailable.
- Timestamp units and sensor mapping have not been independently confirmed.
- Class frequencies are imbalanced; Fall has only 47 windows.
- One window crosses an inferred timestamp reset in the original windowing procedure.

The median timestamp step suggests approximately 51.2 Hz if timestamps are expressed in milliseconds, corresponding to approximately 2.50 seconds per 128-sample window.

## Applications and Interfaces

The project includes interactive Streamlit applications for working with the activity recognition pipeline.

Main capabilities include:

- Loading and exploring Shimmer recordings.
- Visualizing activity signals.
- Extracting statistical features.
- Running classical ML experiments.
- Comparing model performance.
- Managing saved models.
- Predicting activities using previously trained models.
- Visualizing predictions and evaluation results.

## Saved Models and Inference

The classical ML workflow supports model persistence using Joblib.

Saved artifacts can contain:
- Fitted preprocessing and classification pipelines.
- Class labels and feature names.
- Selected hyperparameters.
- Evaluation metadata.
- Library versions.

The project maintains model version information through `models_registry.csv`.

Repeated experimental runs estimate model performance; they are not cumulative training. Final classical models are refitted using all 1,920 feature windows.

**Security:** Joblib files can execute code when loaded. Only load model files from trusted sources.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Data Processing | NumPy, Pandas, SciPy |
| Data Loading | MATLAB files (`.mat`), SciPy |
| Classical Machine Learning | Scikit-learn (KNN, SVM, Decision Trees) |
| Deep Learning | PyTorch, Torchvision |
| CNN Architectures | VGG16, ResNet18 |
| Signal Processing | Gramian Angular Fields (GAF), Continuous Wavelet Transform (CWT) |
| Data Augmentation | Amplitude Scaling, Gaussian Noise |
| Feature Engineering | Statistical Feature Extraction |
| Visualization | Matplotlib |
| Interactive Interfaces | Streamlit |
| Model Persistence | Joblib |
| Experiment Results | CSV, NumPy (`.npy`), Pandas |
| Development Environment | Jupyter Notebook, Google Colab, Visual Studio Code |
| Version Control | Git, GitHub |
| Operating Systems | Windows, Linux (WSL Ubuntu) |

## Repository Structure

```text
Human-Activity-Recognition-ML-DL/
│
├── app.py
├── predict_app.py
├── predict_ui.py
│
├── data_utils.py
├── feature_extraction.py
├── ml_experiments.py
├── model_io.py
├── eda_visualizations.py
├── model_visualizations.py
├── stat_tests.py
│
├── Task3_FINAL_notebook.ipynb
│
├── figures/
│
├── models/
│   └── models_registry.csv
│
├── results/
│   └── task3/
│       ├── transfer_results.csv
│       ├── summary_table.csv
│       ├── pairwise_tests.csv
│       ├── development_comparison.csv
│       └── confusion matrices and figures
│
├── requirements.txt
├── README.md
└── .gitignore
```

The raw dataset and generated model weight files are kept locally and are not committed to the repository.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/HADIL19/Human-Activity-Recognition-ML-DL.git
cd Human-Activity-Recognition-ML-DL
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

Follow the interface instructions to load recordings, explore signals, run experiments, and inspect results.

The Task 3 notebook can be opened using Jupyter Notebook, JupyterLab, or Google Colab.

## Reproducibility and Statistical Analysis

The project uses repeated experiments and statistical comparisons to evaluate model performance.

The classical ML evaluation includes:
- Permutation testing.
- Wilcoxon signed-rank testing.
- Nadeau–Bengio corrected resampled t-tests.
- Holm adjustment.
- Friedman testing.

Repeated splits share data, so statistical p-values should be interpreted cautiously. Results are specific to the dataset and evaluation protocol used.

## Future Work

- Evaluate on verified participant-independent datasets.
- Investigate additional time- and frequency-domain features.
- Explore alternative image representations and CNN architectures.
- Improve class imbalance handling, particularly for Fall.
- Evaluate models on genuinely unseen recordings.
- Investigate deployment possibilities for real-world human activity monitoring.

---

**Project:** Human Activity Recognition on Shimmer Accelerometer Data  
**Author:** Hadil Khelif  
**Repository:** [HADIL19/Human-Activity-Recognition-ML-DL](https://github.com/HADIL19/Human-Activity-Recognition-ML-DL)