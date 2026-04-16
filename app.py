from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
import json
from sentence_transformers import SentenceTransformer
import faiss

app = Flask(__name__)

# ── Load MBTI model ───────────────────────────────────────────────
with open('mbti_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

feature_names = model.feature_names_in_.tolist()
print(f"MBTI model loaded. Expecting {len(feature_names)} features.")

# ── Load Jobs + Build FAISS Index ─────────────────────────────────
print("Loading jobs and building FAISS index...")
with open('final_jobs.json', 'r', encoding='utf-8') as f:
    jobs_data = json.load(f)

jobs_df = pd.DataFrame(jobs_data)
texts = jobs_df['text'].tolist()

embedder = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embedder.encode(texts, show_progress_bar=True)

dimension = embeddings.shape[1]
faiss_index = faiss.IndexFlatL2(dimension)
faiss_index.add(np.array(embeddings))
print(f"FAISS index built with {len(texts)} jobs.")

# ── MBTI → RIASEC Mapping ─────────────────────────────────────────
MBTI_TO_RIASEC = {
    "INFP": ["Artistic", "Social"],
    "INFJ": ["Social", "Artistic"],
    "INTP": ["Investigative"],
    "INTJ": ["Investigative"],
    "ISFP": ["Artistic"],
    "ISFJ": ["Social", "Conventional"],
    "ISTP": ["Realistic"],
    "ISTJ": ["Conventional", "Realistic"],
    "ENFP": ["Artistic", "Social"],
    "ENFJ": ["Social", "Enterprising"],
    "ENTP": ["Enterprising", "Investigative"],
    "ENTJ": ["Enterprising"],
    "ESFP": ["Artistic", "Enterprising"],
    "ESFJ": ["Social", "Enterprising"],
    "ESTP": ["Enterprising", "Realistic"],
    "ESTJ": ["Enterprising", "Conventional"]
}

DIMENSION_MAP = {
    "I": "independent reflective focused work",
    "E": "social interactive team oriented work",
    "N": "creative abstract big picture thinking",
    "S": "practical detail oriented structured work",
    "T": "analytical logical decision making",
    "F": "empathetic people oriented meaningful work",
    "J": "structured organized planned environments",
    "P": "flexible adaptive open ended environments"
}

DESCRIPTION_MAP = {
    "ESTJ": "The Supervisor",   "ENTJ": "The Commander",
    "ESFJ": "The Provider",     "ENFJ": "The Giver",
    "ISTJ": "The Inspector",    "ISFJ": "The Nurturer",
    "INTJ": "The Mastermind",   "INFJ": "The Counselor",
    "ESTP": "The Doer",         "ESFP": "The Performer",
    "ENTP": "The Visionary",    "ENFP": "The Champion",
    "ISTP": "The Craftsman",    "ISFP": "The Composer",
    "INTP": "The Thinker",      "INFP": "The Idealist"
}

def mbti_to_query(mbti):
    parts = [DIMENSION_MAP.get(c, "") for c in mbti]
    base_query = " ".join(parts)
    riasec_tags = " ".join(MBTI_TO_RIASEC.get(mbti, []))
    return base_query + " " + riasec_tags

def retrieve_jobs(mbti, top_k=10):  # fetch 10 to account for filtered ones
    query = mbti_to_query(mbti)
    query_embedding = embedder.encode([query])
    D, I = faiss_index.search(np.array(query_embedding), top_k)
    results = jobs_df.iloc[I[0]][["Title", "text"]]

    # Filter out vague/generic job titles
    filtered = results[~results["Title"].str.contains(
        "All Other|Miscellaneous|Other-NEC|Not Elsewhere|NEC",
        case=False, na=False
    )]

    return filtered.head(5)  # return only top 5 after filtering

# ── Routes ────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        answers = data.get('answers', [])

        if len(answers) != 60:
            return jsonify({'error': f'Expected 60 answers, got {len(answers)}'}), 400

        input_df = pd.DataFrame([answers], columns=feature_names)
        prediction = model.predict(input_df)
        personality_type = le.inverse_transform(prediction)[0]
        description = DESCRIPTION_MAP.get(personality_type, "")

        print(f"Predicted: {personality_type} - {description}")

        # Get career recommendations
        career_results = retrieve_jobs(personality_type, top_k=5)
        careers = career_results["Title"].tolist()

        print(f"Top careers: {careers}")

        return jsonify({
            'personality_type': personality_type,
            'description': description,
            'careers': careers
        })

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ML API is running'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)