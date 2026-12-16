import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack, csr_matrix


# 1. Ucitavanje i ciscenje podataka

df = pd.read_csv("products.csv")

df.columns = df.columns.str.strip()

df = df[["Product Title", "Category Label"]].copy()

df = df.dropna()

df["Product Title"] = df["Product Title"].str.strip()
df["Category Label"] = df["Category Label"].str.strip()

df = df[
    (df["Product Title"] != "") &
    (df["Category Label"] != "")
]

df = df.drop_duplicates().reset_index(drop=True)


# 2. Standardizacija kategorija

category_mapping = {
    "fridge": "Fridges",
    "CPU": "CPUs",
    "Mobile Phone": "Mobile Phones"
}

df["Category Label"] = df["Category Label"].replace(
    category_mapping
)

df = df.drop_duplicates().reset_index(drop=True)


# 3. Uklanjanje konfliktnih podataka

title_key = (
    df["Product Title"]
    .str.lower()
    .str.split()
    .str.join(" ")
)

conflicts = df.groupby(title_key)["Category Label"].nunique()
conflicts = conflicts[conflicts > 1]

df = df[~title_key.isin(conflicts.index)].copy()

df["title_key"] = (
    df["Product Title"]
    .str.lower()
    .str.split()
    .str.join(" ")
)

df = df.drop_duplicates(subset=["title_key"])
df = df.drop(columns=["title_key"])
df = df.reset_index(drop=True)


# 4. Feature Engineering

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


# 5. Podjela podataka

X = df["Product Title"]
y = df["Category Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. TF-IDF vektorizacija

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# 7. Numericke karakteristike

X_train_features = extract_features(X_train)
X_test_features = extract_features(X_test)

scaler = MinMaxScaler(clip=True)

X_train_scaled = scaler.fit_transform(X_train_features)
X_test_scaled = scaler.transform(X_test_features)


# 8. Kombinovanje karakteristika

X_train_combined = hstack([
    X_train_tfidf,
    csr_matrix(X_train_scaled)
]).tocsr()

X_test_combined = hstack([
    X_test_tfidf,
    csr_matrix(X_test_scaled)
]).tocsr()


# 9. Treniranje modela

model = LinearSVC(random_state=42)

model.fit(X_train_combined, y_train)


# 10. Evaluacija modela

predictions = model.predict(X_test_combined)

accuracy = accuracy_score(y_test, predictions)

print("Ukupan broj proizvoda:", len(df))
print("Trening skup:", len(X_train))
print("Testni skup:", len(X_test))

print(f"\nAccuracy: {accuracy:.2%}")

print("\nKlasifikacioni izvjestaj:")

print(classification_report(
    y_test,
    predictions,
    digits=4,
    zero_division=0
))


# 11. Cuvanje modela

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/product_classifier.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

joblib.dump(
    scaler,
    "models/feature_scaler.pkl"
)

print("\nModel je uspjesno treniran i sacuvan!")