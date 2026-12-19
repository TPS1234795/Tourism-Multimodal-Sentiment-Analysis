# Tourism Multimodal Sentiment Analysis Using Text and Images

## Project Overview

Tourism Multimodal Sentiment Analysis is a machine learning project that analyzes tourism-related customer reviews using textual and visual information.

The project uses the Yelp Open Dataset to classify reviews into three sentiment categories: Positive, Negative, and Neutral.

It explores text-based sentiment classification, image-based feature extraction, and multimodal feature fusion to compare the effectiveness of different approaches.

## Objectives

- Analyze tourism-related customer reviews.
- Perform text preprocessing and sentiment classification.
- Extract visual features from tourism-related photographs using ResNet50.
- Combine textual and visual features for multimodal sentiment analysis.
- Compare the performance of text-only, image-only, and multimodal models.
- Develop an interactive application using Streamlit.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch, Torchvision |
| Text Feature Extraction | TF-IDF |
| Image Feature Extraction | ResNet50 |
| Classification Algorithms | Linear SVM, Logistic Regression |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| User Interface | Streamlit |
| Development Environment | Visual Studio Code |

## Dataset Description

The project uses the Yelp Open Dataset.

- Tourism-related businesses: 7,592
- Extracted tourism-related reviews: 403,415
- Available tourism-related photographs: 421
- Businesses with available photographs: 157
- Multimodal review dataset: 30,787 reviews

Sentiment categories are assigned based on review ratings:

- 1–2 stars: Negative
- 3 stars: Neutral
- 4–5 stars: Positive

**Note:** The available photographs are associated with businesses rather than individual reviews. Therefore, image features represent business-level visual information.

## Methodology

### 1. Data Preprocessing
Tourism-related businesses and reviews are filtered from the Yelp dataset. Review text is cleaned and sentiment labels are assigned.

### 2. Text Feature Extraction
TF-IDF is used to convert textual reviews into numerical feature representations.

### 3. Image Feature Extraction
A pretrained ResNet50 model is used to extract 2048-dimensional image features from tourism-related photographs. Features belonging to the same business are aggregated.

### 4. Text-Based Classification
Logistic Regression and Linear SVM classifiers are used for text-based sentiment classification.

### 5. Image-Based Classification
A Linear SVM classifier is trained using the extracted image features.

### 6. Multimodal Feature Fusion
Textual TF-IDF features and aggregated ResNet50 image features are combined and used for sentiment classification.

### 7. Model Optimization and Evaluation
Different neutral class-weight multipliers are evaluated using the validation dataset. Final performance is measured using accuracy, precision, recall, Macro F1-score, and confusion matrices.

## Experimental Results

The following table presents the test performance of the four models.

| Model | Test Accuracy | Macro F1-score |
|---|---:|---:|
| Text-only SVM | 81.15% | 71.04% |
| Image-only SVM | 56.34% | 28.53% |
| Initial Multimodal | 80.76% | 70.33% |
| Optimized Multimodal | 80.04% | 70.32% |

The text-only SVM achieved the highest performance. Combining textual and visual features did not improve the overall classification results in these experiments.

## Project Structure

```text
Tourism-Multimodal-Sentiment-Analysis/
│
├── app.py
├── README.md
├── requirements.txt
│
├── dataset/
│   ├── raw/
│   └── processed/
│       ├── multimodal/
│       └── image_features/
│
├── src/
│   ├── preprocessing/
│   ├── image_processing/
│   └── models/
│
├── saved_models/
│
└── results/
    ├── figures/
    ├── final_test_report.txt
    ├── final_confusion_matrix.csv
    └── final_model_comparison.csv
```

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/TPS1234795/Tourism-Multimodal-Sentiment-Analysis.git
```

### Step 2: Open the Project Folder

```bash
cd Tourism-Multimodal-Sentiment-Analysis
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

**Note:** The raw Yelp dataset and large source photographs are not included in the GitHub repository because of their size. They must be obtained separately. The required processed datasets and trained model files must also be available for the corresponding application and experiments.

## Team Members

| Student Name | Contribution |
|---|---|
| Nikita Behera | Dataset preparation and text-based sentiment classification |
| Sailika Das | Image preprocessing and ResNet50 feature extraction |
| Taniprava Sahoo | Multimodal feature fusion and model optimization |
| Abhilipsa Swain | Model evaluation, result visualization, and user interface |

## Future Enhancements

- Improve neutral sentiment classification.
- Use review-specific photographs for better multimodal analysis.
- Explore advanced transformer-based sentiment models.
- Improve multimodal feature fusion techniques.
- Enhance the interactive application.

## Conclusion

This project demonstrates the application of machine learning and deep learning techniques for tourism sentiment analysis using textual and visual information. Experimental results show that textual reviews provide stronger sentiment information than the available business-level image features.

## Repository

GitHub: https://github.com/TPS1234795/Tourism-Multimodal-Sentiment-Analysis
