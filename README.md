# Resume–Job Match Analyzer

A data-science web application that compares a resume with a job description and
reports a match score, matched skills, missing skills, top keywords and concrete
tailoring suggestions.

Built with **Python, Flask, scikit-learn (TF-IDF + cosine similarity), Pandas/NumPy
stack, HTML/CSS/JavaScript**.

## What it does

- Paste a resume and a job description, or upload a resume as `.txt`, `.pdf` or `.docx`.
- Extracts required skills from the job post using a curated skill taxonomy with aliases
  (for example `sklearn` → scikit-learn, `PowerBI` → Power BI).
- Computes TF-IDF cosine similarity between the two documents with scikit-learn
  (unigrams + bigrams, sublinear term frequency). A pure-Python TF-IDF fallback keeps
  the app runnable if scikit-learn is not installed.
- Final score = **75% skill coverage + 25% calibrated TF-IDF similarity**
  (raw resume-vs-job-post TF-IDF is naturally low, roughly 0.15–0.40 even for a
  good pair, so it is scaled before blending; the raw value is still reported).
- Shows matched skills, missing skills, the job post's top keywords (and whether each
  appears in the resume), detected resume sections, and improvement suggestions.
- Includes a one-click sample (a Mumbai data-analyst intern profile and job post).

> The score is a tailoring guide, not a prediction of any company's ATS decision.
> Never add a skill to a resume unless you genuinely have it.

## Run it locally

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and click **Load sample**, then **Analyze match**.

## Project structure

```
resume-job-match-analyzer/
├── app.py                  # Flask routes: page, /api/analyze, /api/sample, /health
├── analyzer.py             # Skill extraction + TF-IDF scoring (core ML/NLP logic)
├── templates/index.html    # Web page
├── static/style.css
├── static/app.js           # Calls the API and renders the report
├── data/                   # Sample resume + sample job description
├── tests/test_analyzer.py  # Unit tests for the scoring logic
└── requirements.txt
```

## API

`POST /api/analyze` with JSON:

```json
{ "resume": "...", "job_description": "..." }
```

Returns `final_score`, `verdict`, `skill_coverage_percent`,
`tfidf_similarity_percent`, `matched_skills`, `missing_skills`,
`top_keywords` and `recommendations`.

## Tests

```bash
python -m pytest tests/ -q
```

## How to explain it in an interview

1. **Problem:** Freshers apply with one generic resume; recruiters scan for role-specific skills.
2. **Approach:** Two signals — exact skill coverage from a taxonomy, plus TF-IDF cosine
   similarity for overall language match — blended into one transparent score.
3. **Why TF-IDF:** It weights rare, role-specific words higher than common words, and
   cosine similarity compares document direction regardless of length.
4. **Limitations:** The taxonomy needs maintenance; synonyms outside it are missed;
   the score cannot know project quality. Next steps: sentence embeddings, a larger
   skill ontology, and storing application history per job.

## CV bullet

> **Resume–Job Match Analyzer** — Built a Flask web app using Python and scikit-learn
> TF-IDF cosine similarity plus skill-taxonomy matching to score resume–job fit,
> surface missing skills and suggest tailoring actions; supports PDF/DOCX resume upload.
