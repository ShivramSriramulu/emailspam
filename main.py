#!/usr/bin/env python3
"""
Email Spam Detector - Main Entry Point

This script provides a command-line interface for training, evaluating,
and running inference with the spam detection model.
"""

import argparse
import logging
import sys
import os
from pathlib import Path

# Add packages to path
sys.path.append(str(Path(__file__).parent / "packages"))

import joblib
import packages.data_processor as dp
import packages.model_trainer as mt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_data(data_path, encoding="latin-1"):
    """Load and prepare the dataset."""
    logger.info(f"Loading data from {data_path}")
    try:
        prepared_data = dp.prepare_data(data_path, encoding=encoding)
        logger.info(f"Loaded {len(prepared_data['text'])} messages")
        return prepared_data
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        sys.exit(1)


def build_model():
    """Initialize the model architecture."""
    logger.info("Initializing Multinomial Naive Bayes classifier")
    return mt.run_model_training.__defaults__[0]  # Get default model type


def train(data_path, test_size=0.33, random_state=2021, model_dir="./models", vectorizer_dir="./vectors"):
    """Train the spam detection model."""
    logger.info("Starting model training")
    
    # Load data
    prepared_data = load_data(data_path)
    
    # Create train-test split
    logger.info(f"Creating train-test split (test_size={test_size})")
    train_test_data, vectorizer = dp.create_train_test_data(
        prepared_data['text'], 
        prepared_data['label'], 
        test_size, 
        random_state
    )
    
    # Train model
    logger.info("Training Multinomial Naive Bayes classifier")
    model = mt.run_model_training(
        train_test_data['x_train'], 
        train_test_data['x_test'], 
        train_test_data['y_train'], 
        train_test_data['y_test']
    )
    
    # Save model and vectorizer
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(vectorizer_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "spam_detector_model.pkl")
    vectorizer_path = os.path.join(vectorizer_dir, "vectorizer.pickle")
    
    logger.info(f"Saving model to {model_path}")
    joblib.dump(model, model_path)
    
    logger.info(f"Saving vectorizer to {vectorizer_path}")
    joblib.dump(vectorizer, vectorizer_path)
    
    logger.info("Training completed successfully")


def evaluate(model_path, vectorizer_path, data_path, test_size=0.33, random_state=2021):
    """Evaluate the trained model."""
    logger.info("Starting model evaluation")
    
    # Load model and vectorizer
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    
    logger.info(f"Loading vectorizer from {vectorizer_path}")
    vectorizer = joblib.load(vectorizer_path)
    
    # Load and prepare test data
    prepared_data = load_data(data_path)
    train_test_data, _ = dp.create_train_test_data(
        prepared_data['text'], 
        prepared_data['label'], 
        test_size, 
        random_state
    )
    
    # Evaluate
    logger.info("Evaluating model performance")
    accuracy = model.score(train_test_data['x_test'], train_test_data['y_test'])
    y_pred = model.predict(train_test_data['x_test'])
    
    # Print results
    logger.info(f"Model Accuracy: {accuracy:.4f}")
    logger.info("Classification Report:")
    from sklearn.metrics import classification_report
    print(classification_report(train_test_data['y_test'], y_pred))


def infer(model_path, vectorizer_path, text):
    """Run inference on a single text message."""
    logger.info("Running inference")
    
    # Load model and vectorizer
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    
    logger.info(f"Loading vectorizer from {vectorizer_path}")
    vectorizer = joblib.load(vectorizer_path)
    
    # Transform text and predict
    logger.info("Processing input text")
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    
    result = "Spam" if prediction == 1 else "Ham"
    logger.info(f"Prediction: {result}")
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Email Spam Detector - Train, evaluate, and run inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train --data_dir ./data/spam.csv
  python main.py --mode eval --data_dir ./data/spam.csv
  python main.py --mode infer --text "Hello, this is a test message"
        """
    )
    
    parser.add_argument(
        "--mode", 
        choices=["train", "eval", "infer"], 
        required=True,
        help="Operation mode"
    )
    
    parser.add_argument(
        "--data_dir", 
        default="./data/spam.csv",
        help="Path to the dataset (default: ./data/spam.csv)"
    )
    
    parser.add_argument(
        "--test_size", 
        type=float, 
        default=0.33,
        help="Test set size ratio (default: 0.33)"
    )
    
    parser.add_argument(
        "--random_state", 
        type=int, 
        default=2021,
        help="Random seed for reproducibility (default: 2021)"
    )
    
    parser.add_argument(
        "--model_dir", 
        default="./models",
        help="Directory to save/load model (default: ./models)"
    )
    
    parser.add_argument(
        "--vectorizer_dir", 
        default="./vectors",
        help="Directory to save/load vectorizer (default: ./vectors)"
    )
    
    parser.add_argument(
        "--text", 
        help="Text message for inference (required for infer mode)"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.mode == "infer" and not args.text:
        logger.error("--text argument is required for infer mode")
        sys.exit(1)
    
    if args.mode in ["train", "eval"] and not os.path.exists(args.data_dir):
        logger.error(f"Data file not found: {args.data_dir}")
        sys.exit(1)
    
    # Execute mode
    if args.mode == "train":
        train(args.data_dir, args.test_size, args.random_state, args.model_dir, args.vectorizer_dir)
    
    elif args.mode == "eval":
        model_path = os.path.join(args.model_dir, "spam_detector_model.pkl")
        vectorizer_path = os.path.join(args.vectorizer_dir, "vectorizer.pickle")
        
        if not os.path.exists(model_path):
            logger.error(f"Model not found: {model_path}")
            sys.exit(1)
        
        if not os.path.exists(vectorizer_path):
            logger.error(f"Vectorizer not found: {vectorizer_path}")
            sys.exit(1)
        
        evaluate(model_path, vectorizer_path, args.data_dir, args.test_size, args.random_state)
    
    elif args.mode == "infer":
        model_path = os.path.join(args.model_dir, "spam_detector_model.pkl")
        vectorizer_path = os.path.join(args.vectorizer_dir, "vectorizer.pickle")
        
        if not os.path.exists(model_path):
            logger.error(f"Model not found: {model_path}")
            sys.exit(1)
        
        if not os.path.exists(vectorizer_path):
            logger.error(f"Vectorizer not found: {vectorizer_path}")
            sys.exit(1)
        
        result = infer(model_path, vectorizer_path, args.text)
        print(f"Result: {result}")


if __name__ == "__main__":
    main()
