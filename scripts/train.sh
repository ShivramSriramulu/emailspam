#!/bin/bash

# Email Spam Detector - Training Script
# This script trains the spam detection model with default parameters

set -e  # Exit on any error

echo "Starting Email Spam Detector training..."

# Check if data exists
if [ ! -f "./data/spam.csv" ]; then
    echo "Error: Data file not found at ./data/spam.csv"
    echo "Please ensure the dataset is placed in the data directory"
    exit 1
fi

# Run training with default parameters
python main.py \
    --mode train \
    --data_dir ./data/spam.csv \
    --test_size 0.33 \
    --random_state 2021 \
    --model_dir ./models \
    --vectorizer_dir ./vectors

echo "Training completed successfully!"
echo "Model saved to: ./models/spam_detector_model.pkl"
echo "Vectorizer saved to: ./vectors/vectorizer.pickle"
