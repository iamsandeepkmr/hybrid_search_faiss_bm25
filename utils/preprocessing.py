import nltk
nltk.download('punkt') # Ensure that the punkt tokenizer is downloaded for word_tokenize
from nltk.tokenize import word_tokenize

def tokenize_text(text):
    return word_tokenize(text.lower())

def load_corpus(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]