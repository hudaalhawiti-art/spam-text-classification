# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 06:44:27 2026

@author: huda
"""
import joblib 
import sys
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model.joblib")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "..", "vectorizer.joblib")

def main():
     if len(sys.argv) < 2:
         print('Usage: python src/predict.py "free money click now to win"')
         sys.exit(1)
     text = " ".join(sys.argv[1:])

     if not os.path.exists(MODEL_PATH):
       print("Model not found. Run 'python src/train.py' first.")
       sys.exit(1)
       
     model = joblib.load(MODEL_PATH)
     vectorizer = joblib.load(VECTORIZER_PATH)

     text_vec = vectorizer.transform([text])
     prediction = model.predict(text_vec)
     proba = model.predict_proba(text_vec).max()

     print(f"Text: {text}")
     print(f"Predicted label: {prediction} (confidence: {proba:.2f})")
     print(f"Prediction: {prediction[0]}")


if __name__ == "__main__":
    main()




