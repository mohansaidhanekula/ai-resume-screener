# AI Resume Screener
# Uses TF-IDF + Cosine Similarity + OpenAI to screen resumes against job descriptions

import re
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# ============================================================
# 1. TEXT PREPROCESSOR
# ============================================================
def preprocess(text: str) -> str:
    """Clean and normalize text."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ============================================================
# 2. TF-IDF SIMILARITY SCORER
# ============================================================
def compute_similarity(job_desc: str, resume: str) -> float:
    """Compute cosine similarity between job description and resume."""
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([preprocess(job_desc), preprocess(resume)])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score) * 100, 2)


# ============================================================
# 3. KEYWORD EXTRACTOR
# ============================================================
def extract_keywords(job_desc: str) -> list:
    """Extract top keywords from job description."""
    TECH_KEYWORDS = [
        'python', 'java', 'javascript', 'react', 'node', 'sql', 'mongodb',
        'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'keras',
        'nlp', 'computer vision', 'docker', 'kubernetes', 'aws', 'gcp', 'azure',
        'git', 'agile', 'rest api', 'microservices', 'data science', 'pandas',
        'numpy', 'scikit-learn', 'transformers', 'llm', 'generative ai'
    ]
    desc_lower = job_desc.lower()
    found = [kw for kw in TECH_KEYWORDS if kw in desc_lower]
    return found


# ============================================================
# 4. CANDIDATE RANKER
# ============================================================
def rank_candidates(job_desc: str, candidates: list) -> list:
    """Rank all candidates by similarity to job description."""
    keywords = extract_keywords(job_desc)
    results = []
    for candidate in candidates:
        score = compute_similarity(job_desc, candidate['resume'])
        resume_lower = candidate['resume'].lower()
        matched_kw = [kw for kw in keywords if kw in resume_lower]
        missing_kw = [kw for kw in keywords if kw not in resume_lower]
        status = "SHORTLISTED" if score >= 40 else "REJECTED"
        results.append({
            "name": candidate['name'],
            "score": score,
            "status": status,
            "matched_keywords": matched_kw,
            "missing_keywords": missing_kw[:5]
        })
    return sorted(results, key=lambda x: x['score'], reverse=True)


# ============================================================
# DEMO OUTPUT
# ============================================================
if __name__ == "__main__":
    JOB_DESCRIPTION = """
    We are looking for a Machine Learning Engineer with strong Python skills.
    Requirements: Python, TensorFlow, PyTorch, NLP, Deep Learning, REST API,
    Docker, Git, Agile, Scikit-learn, Transformers, LLM experience preferred.
    Must have 2+ years of experience in ML model development and deployment.
    """

    CANDIDATES = [
        {
            "name": "Mohan Sai Dhanekula",
            "resume": """
            Experienced ML Engineer with 2 years of experience. Skills: Python, TensorFlow,
            PyTorch, Scikit-learn, NLP, Transformers, Deep Learning, REST API, Docker, Git,
            Agile methodology. Built PlantDocBot (multimodal AI), GAN implementations,
            Text Classification models. Published research on generative AI.
            """
        },
        {
            "name": "Alice Johnson",
            "resume": """
            Software Developer with 3 years experience in Java, Spring Boot, Microservices.
            Some exposure to Python and SQL. Basic knowledge of ML concepts.
            """
        },
        {
            "name": "Bob Chen",
            "resume": """
            Data Scientist with expertise in Python, Pandas, NumPy, Scikit-learn, NLP.
            Experience with machine learning pipelines, REST API development, Git, Docker.
            """
        },
        {
            "name": "Sarah Williams",
            "resume": """
            React Developer with JavaScript, Node.js, MongoDB, REST API. No ML experience.
            """
        }
    ]

    print("AI RESUME SCREENER")
    print("=" * 60)
    print(f"Job: Machine Learning Engineer")
    print(f"Candidates: {len(CANDIDATES)}")
    print(f"Screened At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    ranked = rank_candidates(JOB_DESCRIPTION, CANDIDATES)

    print(f"\nRANKING RESULTS:")
    print("-" * 60)
    for i, r in enumerate(ranked, 1):
        print(f"\n#{i} {r['name']}")
        print(f"   Match Score : {r['score']}%")
        print(f"   Status      : {r['status']}")
        print(f"   Matched KW  : {', '.join(r['matched_keywords'][:6]) if r['matched_keywords'] else 'None'}")
        print(f"   Missing KW  : {', '.join(r['missing_keywords']) if r['missing_keywords'] else 'None'}")

    shortlisted = [r for r in ranked if r['status'] == 'SHORTLISTED']
    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(shortlisted)}/{len(CANDIDATES)} candidates shortlisted")
    for s in shortlisted:
        print(f"  + {s['name']} ({s['score']}%)")
    print("="*60)
