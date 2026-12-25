"""Core NLP / ML logic for the Resume-Job Match Analyzer.

The analyser combines two transparent signals:

1. Skill coverage - skills named in the job description that also appear
   in the resume (a curated taxonomy with common aliases).
2. TF-IDF cosine similarity - how similar the overall language of the
   resume is to the job description. scikit-learn is used when it is
   installed; a small pure-Python TF-IDF implementation is the fallback
   so the project still runs in a minimal environment.

The final score is a weighted blend of the two. It is a guide for
tailoring a resume, not a prediction of any company's ATS decision.
"""

from __future__ import annotations

import math
import re
from collections import Counter

# ---------------------------------------------------------------------------
# Skill taxonomy: canonical name -> aliases found in real job posts
# ---------------------------------------------------------------------------
SKILL_TAXONOMY: dict[str, list[str]] = {
    # Programming
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "C++": ["c++"],
    "C#": ["c#"],
    "SQL": ["sql"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    # Data science / ML
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Machine Learning": ["machine learning", "ml models", "ml model"],
    "Data Analysis": ["data analysis", "data analytics", "data analyst"],
    "Data Visualization": ["data visualization", "data visualisation", "visualization", "visualisation"],
    "Statistics": ["statistics", "statistical analysis"],
    "Excel": ["excel", "advanced excel", "ms excel"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "NLP": ["nlp", "natural language processing"],
    "Deep Learning": ["deep learning"],
    "A/B Testing": ["a/b testing", "ab testing"],
    "ETL": ["etl"],
    "Data Cleaning": ["data cleaning", "data wrangling"],
    "Feature Engineering": ["feature engineering"],
    "Regression": ["regression"],
    "Classification": ["classification"],
    "Clustering": ["clustering"],
    # Web / backend
    "Flask": ["flask"],
    "Django": ["django"],
    "FastAPI": ["fastapi"],
    "React": ["react", "reactjs"],
    "Node.js": ["node.js", "nodejs", "node"],
    "REST API": ["rest api", "restful api", "restful", "apis", "api"],
    "Git": ["git", "github", "gitlab"],
    "Docker": ["docker"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Linux": ["linux"],
    # QA / testing
    "Manual Testing": ["manual testing"],
    "Automation Testing": ["automation testing", "test automation"],
    "Selenium": ["selenium"],
    "Software Testing": ["software testing", "qa testing", "quality assurance"],
    "Test Cases": ["test cases", "test case"],
    "Bug Tracking": ["bug tracking", "defect tracking", "jira"],
    "API Testing": ["api testing", "postman"],
    # Product / project / business
    "Project Management": ["project management"],
    "Agile": ["agile", "scrum"],
    "Stakeholder Management": ["stakeholder management", "stakeholders"],
    "Market Research": ["market research"],
    "MIS Reporting": ["mis reporting", "mis reports", "mis"],
    "Dashboarding": ["dashboards", "dashboard"],
    "Communication": ["communication skills", "communication"],
    "Problem Solving": ["problem solving", "problem-solving"],
    "Teamwork": ["teamwork", "team player", "collaboration"],
}

STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "will", "are", "our", "this",
    "that", "have", "has", "from", "who", "can", "all", "any", "job", "work",
    "role", "team", "years", "year", "experience", "required", "requirements",
    "responsibilities", "skills", "skill", "knowledge", "ability", "strong",
    "good", "using", "use", "used", "including", "etc", "per", "day", "days",
    "candidate", "candidates", "looking", "join", "opportunity", "company",
    "based", "location", "mumbai", "india", "intern", "internship", "fresher",
    "degree", "bachelor", "master", "related", "field", "plus", "preferred",
    "must", "should", "would", "about", "into", "their", "they", "them",
    "what", "when", "where", "which", "while", "within", "across", "also",
    "other", "more", "most", "such", "than", "then", "these", "those",
}

RESUME_SECTIONS = ["summary", "skills", "projects", "experience", "education", "certifications"]


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def extract_skills(text: str) -> list[str]:
    """Return canonical skills from the taxonomy present in *text*."""
    normalised = _normalise(text)
    found: list[str] = []
    for canonical, aliases in SKILL_TAXONOMY.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9+#.])" + re.escape(alias) + r"(?![a-z0-9+#])"
            if re.search(pattern, normalised):
                found.append(canonical)
                break
    return found


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9+#.]*", _normalise(text))
    return [w.strip(".") for w in words if len(w.strip(".")) > 1 and w.strip(".") not in STOPWORDS]


def _tfidf_similarity_sklearn(resume: str, job: str) -> float | None:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        return None
    try:
        matrix = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        ).fit_transform([resume, job])
    except ValueError:  # empty vocabulary
        return 0.0
    return float(cosine_similarity(matrix[0], matrix[1])[0][0])


def _tfidf_similarity_fallback(resume: str, job: str) -> float:
    """Pure-Python TF-IDF cosine similarity (unigrams + bigrams)."""

    def features(text: str) -> Counter:
        toks = _tokens(text)
        grams = list(toks) + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        return Counter(grams)

    doc_a, doc_b = features(resume), features(job)
    if not doc_a or not doc_b:
        return 0.0
    vocab = set(doc_a) | set(doc_b)

    def vector(doc: Counter) -> dict[str, float]:
        vec = {}
        for term in vocab:
            df = (term in doc_a) + (term in doc_b)
            idf = math.log((1 + 2) / (1 + df)) + 1.0
            tf = 1.0 + math.log(doc[term]) if doc[term] else 0.0
            vec[term] = tf * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    va, vb = vector(doc_a), vector(doc_b)
    return float(sum(va[t] * vb[t] for t in vocab))


def tfidf_similarity(resume: str, job: str) -> tuple[float, str]:
    score = _tfidf_similarity_sklearn(resume, job)
    if score is not None:
        return score, "scikit-learn TF-IDF"
    return _tfidf_similarity_fallback(resume, job), "built-in TF-IDF (install scikit-learn for the library version)"


def top_keywords(job: str, resume: str, limit: int = 18) -> list[dict]:
    resume_tokens = set(_tokens(resume))
    counts = Counter(t for t in _tokens(job) if len(t) > 2)
    return [
        {"keyword": word, "count_in_job": count, "in_resume": word in resume_tokens}
        for word, count in counts.most_common(limit)
    ]


def analyse(resume_text: str, job_text: str) -> dict:
    """Compare a resume with a job description and return a report dict."""
    resume_text = (resume_text or "").strip()
    job_text = (job_text or "").strip()
    if len(resume_text) < 40:
        raise ValueError("Please paste a longer resume (at least a few lines).")
    if len(job_text) < 40:
        raise ValueError("Please paste a longer job description (at least a few lines).")

    required = extract_skills(job_text)
    resume_skills = extract_skills(resume_text)
    matched = [s for s in required if s in resume_skills]
    missing = [s for s in required if s not in resume_skills]

    skill_coverage = (len(matched) / len(required) * 100) if required else None
    similarity, engine = tfidf_similarity(resume_text, job_text)
    tfidf_percent = similarity * 100

    # Resumes and job posts are written in very different styles, so raw
    # TF-IDF cosine similarity between a good pair is usually only 0.15-0.40.
    # Calibrate it onto a 0-100 scale before blending, and report the raw
    # value separately so the maths stays transparent.
    calibrated_tfidf = min(100.0, tfidf_percent * 2.2)
    if skill_coverage is None:
        final = calibrated_tfidf
    else:
        final = 0.75 * skill_coverage + 0.25 * calibrated_tfidf
    final = round(max(0.0, min(100.0, final)), 1)

    if final >= 75:
        verdict = "Strong match"
    elif final >= 55:
        verdict = "Good match"
    elif final >= 35:
        verdict = "Partial match"
    else:
        verdict = "Low match"

    normalised_resume = _normalise(resume_text)
    sections_found = [s.title() for s in RESUME_SECTIONS if s in normalised_resume]
    quantified = len(re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|percent|users|followers|records|rows|projects?|months?|years?)\b", normalised_resume))

    recommendations: list[str] = []
    if missing:
        recommendations.append(
            "Missing skills in this job post: " + ", ".join(missing[:8])
            + ". Add any of these only if you genuinely have them, and show them inside a project bullet, not just a skills list."
        )
    if matched:
        recommendations.append(
            "Lead with your matched skills (" + ", ".join(matched[:6])
            + ") in the summary and first project so a recruiter sees the fit in seconds."
        )
    if quantified == 0:
        recommendations.append(
            "Add numbers to your project bullets (dataset size, accuracy, users, time saved). Quantified results are easier to trust."
        )
    if "Projects" not in sections_found:
        recommendations.append("Add a Projects section - for fresher/intern roles it carries more weight than coursework alone.")
    if final < 55 and missing:
        recommendations.append(
            "This role may be a stretch right now. Either build one small project covering the top missing skill, or prioritise roles closer to your current stack."
        )

    return {
        "final_score": final,
        "verdict": verdict,
        "skill_coverage_percent": round(skill_coverage, 1) if skill_coverage is not None else None,
        "tfidf_similarity_percent": round(tfidf_percent, 1),
        "engine": engine,
        "required_skills": required,
        "matched_skills": matched,
        "missing_skills": missing,
        "resume_skills_detected": resume_skills,
        "top_keywords": top_keywords(job_text, resume_text),
        "resume_sections_found": sections_found,
        "quantified_results_found": quantified,
        "recommendations": recommendations,
        "scoring_note": "Final score = 75% skill coverage + 25% calibrated TF-IDF similarity (raw TF-IDF is shown above; resumes and job posts naturally score low on raw similarity). It guides tailoring; it is not any company's ATS score.",
    }
