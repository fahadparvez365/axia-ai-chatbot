from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os

app = Flask(__name__)

# 1. Models aur Data load karein
print("Axia is waking up...")
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index('faq_index.faiss')
df = pd.read_csv('faq_data.csv')

def get_axia_response(user_question, threshold=1.2):
    # User ke sawal ko vector mein badalna
    query_embedding = model.encode([user_question])
    
    # FAISS search
    distances, indices = index.search(np.array(query_embedding), k=1)
    
    best_distance = distances[0][0]
    best_idx = indices[0][0]

    # Threshold check
    if best_distance > threshold:
        return "❌ Mujhe is sawaal ka jawab nahi pata. Please Syed Ammar (0322-9687134) se contact karein."

    return df['answer'].iloc[best_idx]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"response": "Kuch toh boliye!"})
    
    response = get_axia_response(user_message)
    return jsonify({"response": response})

if __name__ == '__main__':
    app.run(debug=True)