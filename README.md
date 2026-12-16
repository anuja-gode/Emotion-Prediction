
# Emotion Detection Using Deep Learning

## Overview

This project focuses on classifying emotions from textual data using Recurrent Neural Network (RNN) architectures.

The project implements and compares four deep learning models:

- Simple RNN
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- Bidirectional GRU (BiGRU)

The objective is to identify the emotion expressed in a given sentence.

## Dataset

The project uses the [Emotion Dataset](https://huggingface.co/datasets/dair-ai/emotion) from Hugging Face.

It contains text samples categorized into six emotion classes:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Hugging Face Datasets

## Project Workflow

1. Dataset loading and exploration
2. Text preprocessing and tokenization
3. Sequence padding
4. Handling class imbalance using class weights
5. Building and training RNN, LSTM, GRU and BiGRU models
6. Comparing model performance
7. Evaluating predictions using a confusion matrix
8. Saving the trained BiGRU model and tokenizer
9. Testing the model on new text samples

## Model Architecture

The selected BiGRU architecture consists of:

- Embedding Layer (300 dimensions)
- Bidirectional GRU (128 units)
- Dropout (0.5)
- Bidirectional GRU (64 units)
- Dropout (0.5)
- Dense Output Layer with Softmax Activation (6 classes)

## Repository Structure

```text
├── artifacts/
│   ├── BiGRU_Model.keras
│   ├── label_names.json
│   └── tokenizer.pkl
├── results/
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   └── model_comparison.csv
├── emotion_pred.ipynb
└── README.md
```

## Model Evaluation

The four architectures are evaluated using test accuracy and loss.

Additional evaluation is performed using a confusion matrix and classification metrics.

Refer to the notebook and results folder for the actual experimental results.

## Running the Project

1. Open `emotion_pred.ipynb` in Google Colab.
2. Install the dependencies.
3. Execute the notebook cells sequentially.
4. The dataset will be downloaded automatically from Hugging Face.
5. Train the models and evaluate their performance.

## Testing the Saved Model

The trained BiGRU model, tokenizer and emotion labels are available in the `artifacts/` directory.

They can be loaded using TensorFlow/Keras and Python pickle to make predictions on new text samples.
