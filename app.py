"""Flask web app for the Resume-Job Match Analyzer.

Run locally:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""

from __future__ import annotations

import io
import os

from flask import Flask, jsonify, render_template, request

from analyzer import analyse

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB uploads

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def extract_text_from_upload(file_storage) -> str:
    """Extract plain text from an uploaded .txt, .pdf or .docx resume."""
    filename = (file_storage.filename or "").lower()
    raw = file_storage.read()
    if filename.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")
    if filename.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if filename.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(raw))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    raise ValueError("Only .txt, .pdf and .docx resume uploads are supported.")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/sample")
def sample():
    def read(name: str) -> str:
        with open(os.path.join(BASE_DIR, "data", name), encoding="utf-8") as handle:
            return handle.read()

    return jsonify(
        resume=read("sample_resume.txt"),
        job_description=read("sample_job_description.txt"),
    )


@app.route("/api/analyze", methods=["POST"])
def analyze():
    resume_text = ""
    job_text = ""

    if request.files.get("resume_file") and request.files["resume_file"].filename:
        try:
            resume_text = extract_text_from_upload(request.files["resume_file"])
        except Exception as exc:  # surfaced to the user as a clean message
            return jsonify(error=f"Could not read that resume file: {exc}"), 400
        job_text = request.form.get("job_description", "")
        if not resume_text.strip():
            resume_text = request.form.get("resume", "")
    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        resume_text = payload.get("resume", "")
        job_text = payload.get("job_description", "")
    else:
        resume_text = request.form.get("resume", "")
        job_text = request.form.get("job_description", "")

    try:
        report = analyse(resume_text, job_text)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(report)


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    import os

    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
