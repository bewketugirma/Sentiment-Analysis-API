import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os
from datasets import load_dataset

# Load and prepare dataset
def load_data():   

    # Load IMDb dataset from Hugging Face
    dataset = load_dataset("imdb", split="train")
    
    # Convert to DataFrame and select 5,000 samples
    df = dataset.to_pandas()[['text', 'label']]
    df = df.sample(n=5000, random_state=42).reset_index(drop=True)
    
    # Rename columns to match expected format
    df = df.rename(columns={'text': 'review', 'label': 'sentiment'})
    
    # Convert numeric labels to string labels (0 = negative, 1 = positive)
    df['sentiment'] = df['sentiment'].map({0: 'negative', 1: 'positive'})
    
    return df

def train_model():
    # Load data
    df = load_data()
    X = df['review']
    y = df['sentiment']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Vectorize text using TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(random_state=42)
    model.fit(X_train_tfidf, y_train)

    # Evaluate
    y_pred = model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    # Save model and vectorizer
    os.makedirs('models', exist_ok=True)
    with open('models/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    with open('models/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Model and vectorizer saved to 'models/' directory.")

if __name__ == "__main__":
    train_model()