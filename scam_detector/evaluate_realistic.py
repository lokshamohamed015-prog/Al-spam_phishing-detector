"""Evaluate the trained model on a separate hand-curated challenge set.
Run after training: python evaluate_realistic.py
These examples are curated test cases, not a claim of live incident collection.
"""
import joblib, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from train import build

model_path = 'model.joblib'
test_path = 'data/realistic_test.csv'
vec, model = joblib.load(model_path)
df = pd.read_csv(test_path).dropna(subset=['text','label'])
X = build(vec, df.text.astype(str).tolist())
pred = model.predict(X)
df['prediction'] = ['spam' if p == 1 else 'ham' for p in pred]
df['correct'] = df.label == df.prediction
print('Independent challenge-set evaluation')
print('Examples:', len(df), '| Correct:', int(df.correct.sum()), '| Accuracy:', round(accuracy_score(df.label.map({'ham':0,'spam':1}), pred), 3))
print('\nClassification report:')
print(classification_report(df.label.map({'ham':0,'spam':1}), pred, target_names=['ham','spam'], zero_division=0))
print('Confusion matrix [ham, spam]:\n', confusion_matrix(df.label.map({'ham':0,'spam':1}), pred))
print('\nIncorrect predictions:')
wrong = df[~df.correct]
print(wrong[['text','label','prediction','scenario']].to_string(index=False) if len(wrong) else 'None')
df.to_csv('realistic_test_results.csv', index=False, encoding='utf-8-sig')
print('\nSaved realistic_test_results.csv')
