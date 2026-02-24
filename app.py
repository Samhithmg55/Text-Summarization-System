
# ============================================================
# Text Summarization System
# Extractive (TextRank) + Abstractive (Transformer)
# Single File Version - GitHub Ready
# ============================================================

from flask import Flask, request, jsonify
import nltk
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline

nltk.download('punkt')

app = Flask(__name__)

# -------------------------------
# Extractive Summarization (TextRank)
# -------------------------------
def extractive_summary(text, num_sentences=3):
    sentences = nltk.sent_tokenize(text)

    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)

    similarity_matrix = (tfidf_matrix * tfidf_matrix.T).toarray()

    nx_graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(nx_graph)

    ranked_sentences = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)
    summary = " ".join([ranked_sentences[i][1] for i in range(num_sentences)])

    return summary

# -------------------------------
# Abstractive Summarization
# -------------------------------
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def abstractive_summary(text):
    result = summarizer(text, max_length=130, min_length=30, do_sample=False)
    return result[0]['summary_text']

# -------------------------------
# API Endpoints
# -------------------------------

@app.route("/")
def home():
    return jsonify({"message": "Text Summarization System Running"})

@app.route("/summarize/extractive", methods=["POST"])
def summarize_extractive():
    data = request.json
    text = data.get("text")
    summary = extractive_summary(text)
    return jsonify({"summary": summary})

@app.route("/summarize/abstractive", methods=["POST"])
def summarize_abstractive():
    data = request.json
    text = data.get("text")
    summary = abstractive_summary(text)
    return jsonify({"summary": summary})

# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
