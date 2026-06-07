"""
preprocessing.py

Helper module for data preprocessing steps.
Contains functions for text cleaning, stopword removal, lemmatization, and tokenization.

Note: The full dataset preprocessing logic is maintained in the main Jupyter Notebook.
"""
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def clean_text(text):
    """
    Cleans HTML and special characters from text.
    """
    text = re.sub(r'<[^>]+>', '', str(text))
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.lower().strip()

def preprocess_text(text, lemmatize=True):
    """
    Removes stopwords and lemmatizes text.
    """
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    words = text.split()
    if lemmatize:
        words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    else:
        words = [w for w in words if w not in stop_words]
    return " ".join(words)

def tokenize_and_pad(texts, max_words=10000, max_len=200):
    """
    Tokenizes text and pads sequences.
    """
    tokenizer = Tokenizer(num_words=max_words)
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_len)
    return padded, tokenizer
