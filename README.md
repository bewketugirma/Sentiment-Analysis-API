# File: README.md
markdown
# Sentiment Analysis Pipeline with FastAPI and Swagger Documentation

This project implements a sentiment analysis pipeline using scikit-learn to classify movie reviews as positive or negative, with a command-line interface and a FastAPI endpoint with Swagger documentation.

## Prerequisites
- Python 3.8+
- pip

## Installation
1. Clone this repository or download the project files.
2. Install dependencies:
   
   pip install -r requirements.txt
   

## Training the Model
To train the Logistic Regression model with TF-IDF vectorization:

python train.py

This will:
- Load a small dataset (replace with actual IMDb dataset subset in practice)
- Train the model
- Save the trained model and vectorizer to the `models/` directory
- Print the accuracy on the test set

## Making Predictions via Command Line
To predict the sentiment of a review:

python predict.py "Your review text here"

Example:

python predict.py "I loved this movie!"

Output example:

Sentiment: positive (Confidence: 85.23%)


## Running the FastAPI Server
To start the FastAPI server:

uvicorn app:app --host 0.0.0.0 --port 8000

This will start a web server at `http://localhost:8000`.

### Making Predictions via API
Send a POST request to `http://localhost:8000/predict/` with a JSON body:
json
{
    "text": "I loved this movie!"
}

Example using `curl`:

curl -X POST "http://localhost:8000/predict/" -H "Content-Type: application/json" -d '{"text":"I loved this movie!"}'

Response example:
json
{
    "sentiment": "positive",
    "confidence": 85.23
}


### Accessing Swagger Documentation
FastAPI automatically generates Swagger UI documentation. After starting the server, visit:

http://localhost:8000/docs

This provides an interactive interface to:
- View the API's title, description, and version
- Test the `/predict/` endpoint with example inputs
- See the request and response schemas
- Try out the API directly from the browser

## Notes
- The dataset in `train.py` is a small synthetic example. In practice, use a subset of the IMDb dataset (e.g., 5,000 samples) from sources like Kaggle.
- The model uses TF-IDF vectorization with a maximum of 5,000 features and stop-word removal.
- The `models/` directory will be created automatically to store the trained model and vectorizer.
- Ensure the `models/` directory contains the trained model and vectorizer before running `predict.py` or the FastAPI server.
- The Swagger UI at `/docs` provides detailed documentation, including example requests and responses, making it easy to understand and test the API.
