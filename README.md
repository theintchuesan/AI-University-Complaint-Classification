# AI-Based University Complaint Classification and Sentiment Analysis Using Machine Learning

## 1. Project Overview

This project develops an AI-based system that uses Natural Language Processing (NLP) and machine learning to classify university student complaints into predefined categories and identify their sentiment polarity.

The main aim is to help universities understand student complaints more efficiently by automatically identifying the type of issue and whether the complaint expresses negative, neutral, or positive sentiment.

The project uses **TF-IDF and Logistic Regression** for complaint classification and a pretrained **RoBERTa sentiment analysis model** for sentiment prediction.

## 2. Research Question

How effectively can Natural Language Processing and machine learning algorithms classify university student complaints into predefined categories and identify their sentiment polarity?

## 3. Project Objectives

- Preprocess and clean student complaint text.
- Convert text into numerical features using TF-IDF.
- Classify complaints into five predefined categories using Logistic Regression.
- Identify complaint sentiment using a pretrained RoBERTa model.
- Evaluate the classification model using standard performance metrics.
- Develop a simple interactive prototype for analysing new complaints.

## 4. Complaint Categories

The classification model identifies five categories:

- **Infrastructure:** Buildings, classrooms, facilities, and campus conditions.
- **Technical:** Internet, software, platforms, and technical problems.
- **Academic:** Courses, teaching, examinations, and academic issues.
- **Finance:** Tuition fees, payments, scholarships, and financial matters.
- **Administrative:** Registration, documentation, and university administration.

## 5. Technologies and Libraries

The project was developed using Python and Google Colab.

Main technologies and libraries:

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Hugging Face Transformers
- RoBERTa
- PyTorch
- ipywidgets

## 6. Dataset

The project uses the University Students Complaints dataset from Hugging Face.

**Dataset link:**  
https://huggingface.co/datasets/alaminxpro/university-students-complaints

The original dataset contains training and testing records. After preprocessing and removing unusable or duplicate training records, the project uses:

- Training complaints: 268
- Testing complaints: 59
- Number of categories: 5

The dataset includes complaint descriptions and category labels.

## 7. Methodology

The project follows these main steps:

1. **Data Collection:** Download the university complaint dataset.
2. **Data Preprocessing:** Convert text to lowercase, remove unnecessary characters, and clean whitespace.
3. **Feature Extraction:** Apply TF-IDF with a maximum of 3,000 features and unigram/bigram features.
4. **Model Training:** Train a Logistic Regression classifier with balanced class weights.
5. **Model Evaluation:** Evaluate classification performance using accuracy, precision, recall, F1-score, and ROC-AUC.
6. **Sentiment Analysis:** Use a pretrained RoBERTa model to predict negative, neutral, or positive sentiment.
7. **Prototype Development:** Create an interactive interface to analyse new student complaints.

## 8. Classification Results

The Logistic Regression model achieved the following results on the 59-record test set:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 86.44% |
| Macro Precision | 89.73% |
| Macro Recall | 90.56% |
| Macro F1-score | 87.80% |
| Macro ROC-AUC | 99.59% |

These results indicate that the model performed well on the test dataset. However, the test set is relatively small, so further evaluation using a larger dataset is recommended.

**Important:** ROC-AUC measures the model's ability to distinguish between classes; it does not mean that 99.59% of complaints were classified correctly.

## 9. Sentiment Analysis

A pretrained RoBERTa sentiment analysis model was used to estimate the sentiment of 268 training complaints.

The predicted sentiment distribution was:

| Sentiment | Number of Complaints | Percentage |
|---|---:|---:|
| Negative | 189 | 70.52% |
| Neutral | 75 | 27.99% |
| Positive | 4 | 1.49% |

These values represent the model's predictions, not independently verified sentiment labels. The sentiment model was originally trained on social media text, so its predictions may not perfectly reflect the language used in university complaints.

## 10. Project Files

The repository may contain the following files:

- `University_Complaint_Management_AI.ipynb` — Main Google Colab notebook containing the implementation.
- `requirements.txt` — Python libraries required to run the project.
- `University_Complaint_Classification_Presentation_20_Slides.pptx` — Project presentation.
- `final_training_results.csv` — Training dataset with processed results, if included.
- `final_testing_results.csv` — Testing dataset with processed results, if included.

## 11. How to Run the Project

1. Download or clone this repository.
2. Open the `.ipynb` notebook using Google Colab.
3. Install the required libraries if they are not already available.
4. Run the notebook cells in order.
5. Follow the notebook instructions to load the dataset, train the classifier, and perform sentiment analysis.
6. Use the interactive prototype to analyse a new complaint.

Some libraries and pretrained model files may need to be downloaded when running the notebook.

## 12. Limitations and Future Work

The project has several limitations:

- The dataset is relatively small.
- Some complaint categories contain fewer examples than others.
- The sentiment model was pretrained on social media text rather than university complaints.
- Sentiment predictions have not been independently validated against human-labelled sentiment data.

Future improvements could include:

- Collecting a larger and more diverse university complaint dataset.
- Comparing Logistic Regression with additional machine learning algorithms.
- Fine-tuning a transformer model on university complaint data.
- Evaluating sentiment predictions using human-labelled examples.
- Developing a web-based complaint management application.

## 13. Conclusion

This project demonstrates how NLP and machine learning can support the analysis of university student complaints. The Logistic Regression classifier achieved an accuracy of 86.44% on the test dataset, while the pretrained RoBERTa model provided sentiment predictions.

The proposed approach could serve as a starting point for developing intelligent university complaint management systems.

## 14. Author

**Student Project**  
Academic Year: 2026–2027
