# Spam Text Classification

A machine learning project that classifies SMS messages as **spam** or **ham** (not spam) using TF-IDF vectorization and Logistic Regression.

## 📁 Project Structure
```
spam-text-classification/
├── data/
│   └── spam.csv              # SMS Spam Collection dataset
├── src/
│   ├── spam-text-train.py    # Trains and evaluates the model
│   └── predict.py            # Predicts the label of new text
├── .gitignore
└── README.md
```

## ⚙️ How It Works
1. **Data cleaning:** Drops unused columns and renames them to clear labels (`label`, `text`).
2. **Preprocessing:** Text is converted into numeric features using TF-IDF vectorization.
3. **Handling class imbalance:** The dataset is heavily skewed toward "ham" messages (~86%) vs "spam" (~14%). `class_weight="balanced"` is used in Logistic Regression to prevent the model from favoring the majority class.
4. **Training:** A Logistic Regression classifier is trained on the labeled dataset.
5. **Evaluation:** Accuracy, precision, recall, and F1-score are reported on a held-out test split.
6. **Prediction:** The trained model classifies new, unseen text messages.

## 🚀 Getting Started

```bash
# 1. Install dependencies
pip install pandas scikit-learn joblib

# 2. Train the model
python src/spam-text-train.py

# 3. Predict on new text
python src/predict.py "free money click now to win"
```

## 📊 Results

Trained on the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (5,572 messages), 70/30 train-test split, with `class_weight="balanced"` to address class imbalance:

```
Accuracy: 0.98

              precision    recall  f1-score   support

         ham       0.99      0.99      0.99      1448
        spam       0.94      0.92      0.93       224

    accuracy                           0.98      1672
   macro avg       0.96      0.95      0.96      1672
weighted avg       0.98      0.98      0.98      1672
```

**Before addressing class imbalance**, spam recall was only 0.73 — the model missed over a quarter of actual spam messages. Adding `class_weight="balanced"` raised spam recall to 0.92, a meaningful improvement for a spam filter's real-world job (catching spam matters more than occasional false alarms).

## 🛠️ Tools & Libraries
- Python
- scikit-learn
- pandas
- TF-IDF (feature extraction)

## 📌 Notes / Next Steps
- Try alternative models (Naive Bayes, Linear SVM) for comparison
- Experiment with n-grams (`ngram_range=(1,2)`) to capture short phrases, not just single words
- Could be extended with deep learning (e.g. fine-tuned BERT) for harder, more nuanced spam detection

## 👩‍💻 Author
**Huda Alhawiti** — Computer Engineer | AI & Machine Learning
[LinkedIn](https://linkedin.com/in/huda-h-alhawiti)
