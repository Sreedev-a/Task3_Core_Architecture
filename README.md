# Task 3 - Core Architecture

## Project Structure

- data/
- features/
- model/
- evaluate/
- config/

## Configuration

All paths, random seeds and parameters are stored inside config.yaml.

## Running

python src/train.py

## Baseline Model

DummyClassifier from Scikit-Learn.

## Evaluation

Accuracy is calculated on the test dataset.

## Experiment Logging

Results are stored in logs/experiment_log.txt.

## Adding a New Model

Open model.py.

Replace DummyClassifier with any other Scikit-Learn model.

Example:

from sklearn.linear_model import LogisticRegression

def get_model():
    return LogisticRegression()