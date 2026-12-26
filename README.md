# Diabetes Prediction using Machine Learning

A beginner project that predicts the chance of diabetes from health measurements using logistic regression.

## Dataset
Pima Indians Diabetes dataset (768 records, originally from the US National Institute of Diabetes and Digestive and Kidney Diseases).
All patients are women aged 21 or older of Pima Indian heritage.

## Steps
1. Treat impossible zero values as missing and fill them with the median
2. Split the data: 80% training, 20% testing
3. Scale the features and train the model
4. Evaluate, then predict for new input

## Results (test data)
| Measure | Score |
|---|---|
| Accuracy | 73.4% |
| Recall (diabetes cases found) | 70.4% |

## How to run
```bash
pip install -r requirements.txt
python diabetes_model.py
```

## Limitations
This is a learning project, not a medical tool. The data is small and from one population, so results may not apply to others.
