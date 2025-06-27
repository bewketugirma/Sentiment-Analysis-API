import sys
import pickle
import os

def load_model_and_vectorizer():
    if not os.path.exists('models/vectorizer.pkl') or not os.path.exists('models/model.pkl'):
        raise FileNotFoundError("Model or vectorizer not found. Run train.py first.")
    
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

def predict_sentiment(review_text):
    vectorizer, model = load_model_and_vectorizer()
    
    # Vectorize input text
    X = vectorizer.transform([review_text])
    
    # Predict
    prediction = model.predict(X)[0]
    confidence = model.predict_proba(X)[0]
    confidence_score = max(confidence) * 100  # Convert to percentage
    
    return prediction, confidence_score

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py \"Your review text\"")
        sys.exit(1)
    
    review_text = sys.argv[1]
    try:
        sentiment, confidence = predict_sentiment(review_text)
        print(f"Sentiment: {sentiment} (Confidence: {confidence:.2f}%)")
    except Exception as e:
        print(f"Error: {str(e)}")