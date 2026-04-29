
# AI Voice Analysis & Respiratory Classification

This repository contains a collection of Jupyter notebooks dedicated to the analysis of audio signals, ranging from fundamental signal processing to deep learning classification of lung sounds and clinical voice data management

## 📂 Project Structure

### 1. Audio Baseline 
This notebook establishes a deep learning pipeline for classifying respiratory sounds using the **ICBHI dataset**
*   **Data Labeling:** Automatically parses annotations to categorize segments as *Normal*, *Crackle*, *Wheeze*, or *Both*
*   **Feature Extraction:** Converts raw audio into Mel-spectrograms for visual feature representation
*   **Modeling:** Utilizes a **ResNet18 CNN** architecture (pre-trained on ImageNet) to perform multiclass classification
*   **Performance:** Includes classification reports and OVR (One-vs-Rest) ROC curves to evaluate diagnostic accuracy

### 2. Audio Feature Exploration
A technical deep dive into the mathematical foundations of audio analysis
*   **Signal Processing:** Implementation of Discrete Fourier Transforms (DFT) and amplitude spectrum analysis
*   **Time-Frequency Analysis:** Visualization of the Short-Time Fourier Transform (STFT) to understand how frequency content evolves over time

### 3. Clinical Data Pipeline (Foch Hospital)
A specialized toolset for organizing and preprocessing clinical voice recordings
*   **Record Sorting:** Filters and identifies pre-operative (pre-op) voice recordings for surgical outcome analysis
*   **Data Extraction:** Aggregates patient metadata from various Excel formats, specifically tracking **TMP** (Maximal Phonation Time) and **VSL** (Vocal Severity Level)
*   **File Automation:** Includes scripts to standardize and rename clinical audio files into a unified naming convention (e.g., `patient_001_NAME.wav`) for easier machine learning segmentation

## 🛠️ Requirements

To run these notebooks, you will need the following libraries:
*   `librosa` & `torchaudio`: Audio loading and feature extraction
*   `torch` & `torchvision`: Deep learning framework and ResNet models
*   `pandas` & `numpy`: Data manipulation
*   `matplotlib` & `seaborn`: Visualization
*   `sklearn`: Model evaluation metrics and data splitting

## 🔬 Results
The current baseline model achieved significant performance on the ICBHI dataset, with the classification report indicating high recall for "Normal" breath sounds and varying levels of precision for pathological sounds like "Crackles" and "Wheezes"

---
*Developed in collaboration with Fondation et Hôpital Foch.
