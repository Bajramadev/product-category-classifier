import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import hstack, csr_matrix


# Ucitavanje sacuvanog modela i alata
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models/product_classifier.pkl"
)

vectorizer = joblib.load(
    BASE_DIR / "models/tfidf_vectorizer.pkl"
)

scaler = joblib.load(
    BASE_DIR / "models/feature_scaler.pkl"
)


# Izdvajanje dodatnih karakteristika
def extract_features(titles):

    features = pd.DataFrame(index=titles.index)

    features["title_length"] = titles.str.len()

    features["word_count"] = titles.str.split().str.len()

    features["digit_count"] = titles.str.count(r"\d")

    features["uppercase_count"] = titles.str.count(r"[A-Z]")

    features["has_number"] = (
        titles.str.contains(r"\d").astype(int)
    )

    features["digit_ratio"] = (
        features["digit_count"] /
        features["title_length"].clip(lower=1)
    )

    return features


# Funkcija za predvidjanje kategorije
def predict_category(title):

    titles = pd.Series([title])

    text_features = vectorizer.transform(titles)

    numeric_features = extract_features(titles)

    scaled_features = scaler.transform(numeric_features)

    combined_features = hstack([
        text_features,
        csr_matrix(scaled_features)
    ]).tocsr()

    prediction = model.predict(combined_features)

    return prediction[0]


# Interaktivno testiranje modela
print("=" * 50)
print("PRODUCT CATEGORY CLASSIFIER")
print("=" * 50)

print("Unesite naziv proizvoda.")
print("Za izlazak iz programa upisite exit.")

while True:

    title = input("\nNaziv proizvoda: ").strip()

    if title.lower() == "exit":
        print("Program je zavrsen.")
        break

    if not title:
        print("Naziv proizvoda ne moze biti prazan.")
        continue

    category = predict_category(title)

    print("Predvidjena kategorija:", category)