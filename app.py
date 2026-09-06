"""
Flask app for the Research Paper Assistant.

Run with:
    python app.py

Then open http://localhost:5000 in your browser.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend"))

from flask import Flask, request, jsonify, render_template
from config import RAW_PDF_DIR
from ingest import ingest_pdf
from ask import ask_question_detailed
from vectorstore.chroma_client import list_papers, delete_paper

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/papers", methods=["GET"])
def get_papers():
    """Returns the list of currently ingested papers."""
    try:
        papers = list_papers()
        return jsonify({"papers": papers})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def upload():
    """
    Accepts one or more PDF files, saves them, and ingests each one.
    Returns per-file status so the UI can show progress for each upload.
    """
    files = request.files.getlist("files")

    if not files:
        return jsonify({"error": "No files received"}), 400

    results = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            results.append({
                "filename": file.filename,
                "status": "error",
                "message": "Only PDF files are supported"
            })
            continue

        try:
            save_path = os.path.join(RAW_PDF_DIR, file.filename)
            file.save(save_path)
            ingest_pdf(save_path)
            results.append({
                "filename": file.filename,
                "status": "success",
                "message": "Ingested successfully"
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "error",
                "message": str(e)
            })

    return jsonify({"results": results})


@app.route("/api/ask", methods=["POST"])
def ask():
    """
    Body: {"question": "...", "papers": ["paper1.pdf", ...] (optional)}
    Returns: {"answer": "...", "sources": [{"paper", "page"}, ...]}
    """
    data = request.get_json()
    question = data.get("question", "").strip()
    paper_filter = data.get("papers") or None  # empty list -> None (search all)

    if not question:
        return jsonify({"error": "Question is empty"}), 400

    try:
        # ask_question_detailed now returns answer, sources, query_type,
        # and an optional citation-validation warning -- all passed through
        # as-is so the frontend can display them.
        result = ask_question_detailed(question, paper_names=paper_filter)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/papers/<path:paper_name>", methods=["DELETE"])
def remove_paper(paper_name):
    """Removes a paper (and its chunks) from the library."""
    try:
        delete_paper(paper_name)
        return jsonify({"status": "deleted", "paper": paper_name})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
