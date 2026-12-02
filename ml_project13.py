from pathlib import Path
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


STOP_WORDS = {
    'और', 'भी', 'का', 'है', 'यह', 'से', 'को', 'पर', 'थे', 'था', 'की', 'कर', 'लिए', 'तो', 'में',
    'कि', 'जो', 'हो', 'गया', 'रहा', 'एक', 'नहीं', 'तक', 'आप', 'हम', 'क्या', 'जब', 'या', 'थी',
    'हैं', 'हुई', 'हुए', 'किया', 'किए', 'दिया', 'दिए', 'सकता', 'सकते', 'रही', 'रखें', 'रखा',
    'रखते', 'रखती', 'रखता', 'जाता', 'जाती', 'जाते', 'जाना', 'जाने'
}


def clean_text(text):
    text = re.sub(r'[^\u0900-\u097F\s]', ' ', str(text))
    words = re.sub(r'\s+', ' ', text).strip().split()
    return ' '.join(word for word in words if word not in STOP_WORDS)


def main():
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / 'train.csv'
    model_path = project_dir / 'hindi_sentiment_model.pkl'

    df = pd.read_csv(data_path, encoding='utf-8-sig')
    required_columns = {'text', 'experience'}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f'Missing required columns: {sorted(missing_columns)}')

    df = df.dropna(subset=['text', 'experience']).copy()
    df['text'] = df['text'].map(clean_text)
    df = df[df['text'].str.len() > 0]

    X_train, X_test, y_train, y_test = train_test_split(
        df['text'],
        df['experience'],
        test_size=0.2,
        random_state=42,
        stratify=df['experience']
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    print(classification_report(y_test, predictions, zero_division=0))
    joblib.dump((vectorizer, model), model_path)
    print(f'Model saved to: {model_path}')

    samples = ['यह फिल्म बहुत अच्छी है', 'यह बहुत खराब अनुभव था']
    sample_predictions = model.predict(vectorizer.transform([clean_text(text) for text in samples]))
    for sample, label in zip(samples, sample_predictions):
        print(f'{sample} => Sentiment: {label}')


if __name__ == '__main__':
    main()
