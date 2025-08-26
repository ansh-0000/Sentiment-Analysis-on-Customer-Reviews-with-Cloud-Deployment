import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# Sample dataset (you can replace with Kaggle/CSV dataset)
data = {
    "review": [
        "I love this product", "This is amazing", "I am very happy",
        "Worst experience ever", "I hate this", "Terrible product",
        "Really good quality", "Not worth the money", "Excellent!", "So bad"
    ],
    "sentiment": ["positive", "positive", "positive", 
                  "negative", "negative", "negative", 
                  "positive", "negative", "positive", "negative"]
}

df = pd.DataFrame(data)

# Preprocess
X = df['review']
y = df['sentiment']

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model & vectorizer
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
