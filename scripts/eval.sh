#!/bin/bash

# Email Spam Detector - Evaluation Script
# This script evaluates the trained spam detection model

set -e  # Exit on any error

echo "Starting Email Spam Detector evaluation..."

# Check if data exists
if [ ! -f "./data/spam.csv" ]; then
    echo "Error: Data file not found at ./data/spam.csv"
    echo "Please ensure the dataset is placed in the data directory"
    exit 1
fi

# Check if model exists
if [ ! -f "./models/spam_detector_model.pkl" ]; then
    echo "Error: Model file not found at ./models/spam_detector_model.pkl"
    echo "Please run training first: ./scripts/train.sh"
    exit 1
fi

# Check if vectorizer exists
if [ ! -f "./vectors/vectorizer.pickle" ]; then
    echo "Error: Vectorizer file not found at ./vectors/vectorizer.pickle"
    echo "Please run training first: ./scripts/train.sh"
    exit 1
fi

# Run evaluation with default parameters
python main.py \
    --mode eval \
    --data_dir ./data/spam.csv \
    --test_size 0.33 \
    --random_state 2021 \
    --model_dir ./models \
    --vectorizer_dir ./vectors

echo "Evaluation completed successfully!"
