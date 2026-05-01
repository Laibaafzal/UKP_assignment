import numpy as np
import joblib
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

dataset = load_dataset("papluca/language-identification")
train_data = dataset["train"]

texts = [item["text"] for item in train_data]
labels = [item["labels"] for item in train_data]

X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)
print("Building model...")

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5)
    )),
    ("clf", MultinomialNB())
])

model.fit(X_train, y_train)
print("Model training completed successfully.")

y_pred = model.predict(X_test)

print("\n=== MODEL PERFORMANCE ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, "language_identifier.pkl")
print("\nModel saved as language_identifier.pkl")

samples = [
    "This is a beautiful movie",
    "یہ ایک خوبصورت فلم ہے",
    "C'est un très bon film",
    "Das ist ein guter Film",
    "यह एक अच्छी फिल्म है",
    "Это хороший фильм",
    "Dit is een goede film"
]

print("\n=== CUSTOM PREDICTIONS ===")
for text in samples:
    pred = model.predict([text])[0]
    print(f"Input: {text}")
    print(f"Predicted Language: {pred}\n")
