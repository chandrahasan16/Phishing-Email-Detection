import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

emails = [
    "Congratulations you won a free iPhone click here",
    "Your bank account has been suspended verify now",
    "Claim your reward immediately",
    "Urgent login to secure your account",
    "Meeting at 3 PM tomorrow",
    "Project report attached",
    "Team meeting scheduled for Monday",
    "Thank you for your purchase"
]

labels = [
    "Phishing",
    "Phishing",
    "Phishing",
    "Phishing",
    "Safe",
    "Safe",
    "Safe",
    "Safe"
]

df = pd.DataFrame({
    "email": emails,
    "label": labels
})

X = df["email"]
y = df["label"]

vectorizer = TfidfVectorizer()

X_features = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.25,
    random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

while True:
    text = input("\nEnter Email Text (type exit to quit): ")

    if text.lower() == "exit":
        break

    sample = vectorizer.transform([text])
    result = model.predict(sample)[0]

    print("Prediction:", result)