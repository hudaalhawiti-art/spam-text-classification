# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 05:45:55 2026

@author: HUDA
"""
"""
Predict the label of a ham ans spam text sample using the trained model.
Usage: python src/predict.py "your text here"
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os



DATA_PATH = "C:/Users/96658/OneDrive/Desktop/text-classification-project/spam-text-classification/data/spam.csv"
DATA_PATH = os.path.join(os.path.join(__file__), "..", "data", "spam.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model.joblib")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "..", "vectorizer.joblib")

def main():
    # 1. Load data
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'])
    df= df.rename(columns={'v1': 'lebel','v2': 'text'})
    print(df.columns)
    print(df.head())
    X = df['text']
    y = df['lebel']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    print(X_train.shape, X_test.shape)

    vectorizer = TfidfVectorizer(stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(X_train_vec.shape, X_test_vec.shape)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print(accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    """
    Predict the label of a ham or spam text sample using the trained model.
    Usage: python src/predict.py "your text here"
    """



    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
             main()