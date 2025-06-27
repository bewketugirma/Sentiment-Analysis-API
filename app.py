from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import utils.transport
import utils.session
app = FastAPI(
    title="Sentiment Analysis API",
    description="A simple API to predict the sentiment (positive or negative) of movie reviews using a Logistic Regression model with TF-IDF vectorization.",
    version="1.0.0"
)

# Pydantic model for request body
class Review(BaseModel):
    text: str
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "I loved this movie!"
                }
            ]
        }
    }

# Pydantic model for response
class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "sentiment": "positive",
                    "confidence": 85.23
                }
            ]
        }
    }

# Load model and vectorizer
def load_model_and_vectorizer():
    if not os.path.exists('models/vectorizer.pkl') or not os.path.exists('models/model.pkl'):
        raise FileNotFoundError("Model or vectorizer not found. Run train.py first.")
    
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

# Load model at startup
vectorizer, model = load_model_and_vectorizer()

@app.post(
    "/predict/",
    response_model=PredictionResponse,
    summary="Predict sentiment of a movie review",
    description="Takes a movie review text and returns the predicted sentiment (positive or negative) along with a confidence score."
)
async def predict_sentiment(review: Review):
    try:
        # Vectorize input text
        X = vectorizer.transform([review.text])
        
        # Predict
        prediction = model.predict(X)[0]
        confidence = model.predict_proba(X)[0]
        confidence_score = max(confidence) * 100  # Convert to percentage
        
        return {
            "sentiment": prediction,
            "confidence": round(confidence_score, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")