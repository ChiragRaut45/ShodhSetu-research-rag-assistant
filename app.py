
"""
ShodhSetu - AI Research Paper Assistant

Production-oriented Flask application.

Features:
- Secure anonymous sessions
- Supabase pgvector integration
- Private PDF storage
- Gemini answer generation
- API rate limiting
- CSRF protection
- Concurrent upload protection
- Session-wise document limits
- Temporary file processing
- Failed ingestion cleanup
"""

import os
import sys
import tempfile
import threading

from datetime import timedelta
from urllib.parse import urlsplit

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "backend"
    )
)

from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    session
)

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from werkzeug.utils import secure_filename

from config import (
    FLASK_SECRET_KEY,
    SESSION_EXPIRY_HOURS,
    MAX_PDF_SIZE
)

from ingest import ingest_pdf
from ask import ask_question_detailed
from storage.pdf_storage import upload_pdf

from vectorstore.supabase_client import (
    create_session,
    is_session_active,
    create_document,
    list_papers,
    delete_paper
)


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

if not FLASK_SECRET_KEY:
    raise RuntimeError("FLASK_SECRET_KEY is missing.")

PRODUCTION = (
    os.getenv("PRODUCTION", "false").lower() == "true"
)

MAX_PAPERS_PER_SESSION = 5
MAX_FILES_PER_UPLOAD = 3
MAX_QUESTION_LENGTH = 2000

PUBLIC_ORIGIN = os.getenv(
    "PUBLIC_ORIGIN", ""
).rstrip("/")

if PRODUCTION and not PUBLIC_ORIGIN:
    raise RuntimeError(
        "PUBLIC_ORIGIN is required in production."
    )

app.config.update(

    SECRET_KEY=FLASK_SECRET_KEY,

    SESSION_COOKIE_HTTPONLY=True,

    SESSION_COOKIE_SAMESITE="Lax",

    SESSION_COOKIE_SECURE=PRODUCTION,

    PERMANENT_SESSION_LIFETIME=timedelta(
        hours=SESSION_EXPIRY_HOURS
    ),

    SESSION_REFRESH_EACH_REQUEST=False,

    MAX_CONTENT_LENGTH=64 * 1024 * 1024
)


# ==========================================
# API RATE LIMITING
# ==========================================

limiter = Limiter(

    key_func=get_remote_address,

    app=app,

    default_limits=[
        "200 per day",
        "60 per hour"
    ],

    storage_uri="memory://"
)


def session_rate_key():

    return session.get(
        "session_id",
        get_remote_address()
    )


# ==========================================
# CONCURRENT PROCESSING PROTECTION
# ==========================================

# Only one heavy PDF ingestion at a time.
# Helps control CPU, RAM and Gemini usage.

upload_lock = threading.Lock()


# ==========================================
# CSRF / SAME-ORIGIN PROTECTION
# ==========================================

@app.before_request
def protect_api_requests():

    if request.method not in (
        "POST", "PUT", "PATCH", "DELETE"
    ):
        return

    if not request.path.startswith("/api/"):
        return

    expected_origin = (
        PUBLIC_ORIGIN
        if PRODUCTION
        else request.host_url.rstrip("/")
    )

    origin = request.headers.get("Origin")

    if not origin:

        referer = request.headers.get("Referer")

        if referer:

            parsed = urlsplit(referer)

            origin = (
                f"{parsed.scheme}://{parsed.netloc}"
            )

    if not origin or origin != expected_origin:

        return jsonify({
            "error": "Unauthorized request origin."
        }), 403


# ==========================================
# SECURE SESSION MANAGEMENT
# ==========================================

@app.before_request
def initialize_session():

    if request.endpoint == "static":
        return

    if request.endpoint is None:
        return

    if request.endpoint == "health":
        return

    session_id = session.get("session_id")

    if session_id and is_session_active(session_id):
        return

    session.clear()

    # Create new sessions only when opening the
    # application or requesting the paper library.
    if request.method == "GET" and request.endpoint in (
        "index", "get_papers"
    ):

        session["session_id"] = create_session()

        session.permanent = True

    else:

        return jsonify({
            "error": (
                "Session expired. "
                "Please refresh the page."
            )
        }), 401


def current_session_id():

    return session["session_id"]


# ==========================================
# SECURITY RESPONSE HEADERS
# ==========================================

@app.after_request
def add_security_headers(response):

    response.headers["X-Content-Type-Options"] = (
        "nosniff"
    )

    response.headers["X-Frame-Options"] = (
        "SAMEORIGIN"
    )

    response.headers["Referrer-Policy"] = (
        "strict-origin-when-cross-origin"
    )

    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )

    if request.path.startswith("/api/"):

        response.headers["Cache-Control"] = (
            "no-store, private"
        )

    return response


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def index():

    return render_template("index.html")


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health")
@limiter.exempt
def health():

    return jsonify({
        "status": "healthy",
        "application": "ShodhSetu"
    })


# ==========================================
# GET SESSION PAPERS
# ==========================================

@app.route("/api/papers", methods=["GET"])
def get_papers():

    try:

        papers = list_papers(
            current_session_id()
        )

        return jsonify({
            "papers": papers
        })

    except Exception:

        app.logger.error("Failed to list papers")

        return jsonify({
            "error": "Unable to load papers."
        }), 500


# ==========================================
# UPLOAD AND INGEST PDF
# ==========================================

@app.route("/api/upload", methods=["POST"])
@limiter.limit("3 per hour")
@limiter.limit(
    "3 per hour",
    key_func=session_rate_key
)
@limiter.shared_limit(
    "10 per hour",
    scope="global-upload",
    key_func=lambda: "global"
)
def upload():

    files = request.files.getlist("files")

    if not files:

        return jsonify({
            "error": "No files received."
        }), 400

    if len(files) > MAX_FILES_PER_UPLOAD:

        return jsonify({
            "error": (
                f"Maximum {MAX_FILES_PER_UPLOAD} "
                "PDFs per upload."
            )
        }), 400

    # Prevent simultaneous heavy PDF processing
    if not upload_lock.acquire(blocking=False):

        return jsonify({
            "error": (
                "Another PDF is being processed. "
                "Please try again shortly."
            )
        }), 429

    try:

        return process_upload(files)

    finally:

        upload_lock.release()


def process_upload(files):

    session_id = current_session_id()

    results = []

    for file in files:

        original_filename = file.filename or ""

        filename = secure_filename(
            original_filename
        )

        document = None

        # Validate file extension
        if not filename.lower().endswith(".pdf"):

            results.append({
                "filename": original_filename,
                "status": "error",
                "message": "Only PDF files are supported."
            })

            continue

        try:

            # Check session document limit
            existing_papers = list_papers(session_id)

            if len(existing_papers) >= MAX_PAPERS_PER_SESSION:

                results.append({
                    "filename": filename,
                    "status": "error",
                    "message": (
                        f"Maximum {MAX_PAPERS_PER_SESSION} "
                        "papers per session."
                    )
                })

                continue

            # Prevent duplicate uploads
            if filename in existing_papers:

                results.append({
                    "filename": filename,
                    "status": "error",
                    "message": "This paper is already uploaded."
                })

                continue

            # Validate file size
            content = file.read(MAX_PDF_SIZE + 1)

            if len(content) > MAX_PDF_SIZE:

                results.append({
                    "filename": filename,
                    "status": "error",
                    "message": "PDF exceeds the 20 MB limit."
                })

                continue

            # Validate PDF signature
            if not content.startswith(b"%PDF-"):

                results.append({
                    "filename": filename,
                    "status": "error",
                    "message": "Invalid PDF file."
                })

                continue

            # Temporary local processing
            with tempfile.TemporaryDirectory() as temp_dir:

                save_path = os.path.join(
                    temp_dir,
                    filename
                )

                with open(save_path, "wb") as temp_file:

                    temp_file.write(content)

                # Register document in Supabase
                document = create_document(
                    session_id,
                    filename
                )

                document_id = document["document_id"]

                # Upload PDF to private storage
                upload_pdf(
                    save_path,
                    session_id,
                    document_id
                )

                # Extract chunks and store embeddings
                total_chunks = ingest_pdf(
                    save_path,
                    session_id,
                    document_id
                )

            results.append({
                "filename": filename,
                "status": "success",
                "message": "Ingested successfully",
                "chunks": total_chunks
            })

        except Exception:

            app.logger.error("PDF ingestion failed")

            # Roll back failed ingestion
            if document is not None:

                try:

                    delete_paper(
                        filename,
                        session_id
                    )

                except Exception:

                    app.logger.error(
                        "Failed ingestion cleanup"
                    )

            results.append({
                "filename": filename,
                "status": "error",
                "message": (
                    "PDF processing failed. "
                    "Please try again."
                )
            })

    return jsonify({
        "results": results
    })


# ==========================================
# ASK RESEARCH QUESTION
# ==========================================

@app.route("/api/ask", methods=["POST"])
@limiter.limit("20 per hour")
@limiter.limit(
    "20 per hour",
    key_func=session_rate_key
)
@limiter.shared_limit(
    "60 per hour",
    scope="global-ask",
    key_func=lambda: "global"
)
def ask():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "error": "Invalid request."
        }), 400

    question = data.get("question", "")

    if not isinstance(question, str):

        return jsonify({
            "error": "Invalid question."
        }), 400

    question = question.strip()

    paper_filter = data.get("papers")

    if not question:

        return jsonify({
            "error": "Question is empty."
        }), 400

    if len(question) > MAX_QUESTION_LENGTH:

        return jsonify({
            "error": (
                f"Question cannot exceed "
                f"{MAX_QUESTION_LENGTH} characters."
            )
        }), 400

    # Validate selected papers
    if paper_filter is not None:

        if (
            not isinstance(paper_filter, list)
            or len(paper_filter) > MAX_PAPERS_PER_SESSION
            or not all(
                isinstance(paper, str)
                for paper in paper_filter
            )
        ):

            return jsonify({
                "error": "Invalid paper selection."
            }), 400

    # Prevent retrieval during partial ingestion
    if upload_lock.locked():

        return jsonify({
            "error": (
                "PDF processing is in progress. "
                "Please wait."
            )
        }), 409

    try:

        result = ask_question_detailed(

            question=question,

            session_id=current_session_id(),

            paper_names=paper_filter or None
        )

        return jsonify(result)

    except Exception:

        app.logger.error(
            "Question answering failed"
        )

        return jsonify({
            "error": (
                "Unable to generate answer. "
                "Please try again."
            )
        }), 500


# ==========================================
# DELETE SESSION PAPER
# ==========================================

@app.route(
    "/api/papers/<path:paper_name>",
    methods=["DELETE"]
)
@limiter.limit("10 per hour")
def remove_paper(paper_name):

    if not upload_lock.acquire(blocking=False):

        return jsonify({
            "error": (
                "PDF processing is in progress. "
                "Please wait."
            )
        }), 409

    try:

        deleted = delete_paper(
            paper_name,
            current_session_id()
        )

        if not deleted:

            return jsonify({
                "error": "Paper not found."
            }), 404

        return jsonify({
            "status": "deleted",
            "paper": paper_name
        })

    except Exception:

        app.logger.error("Paper deletion failed")

        return jsonify({
            "error": "Unable to delete paper."
        }), 500

    finally:

        upload_lock.release()


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "Upload exceeds the allowed size."
    }), 413


@app.errorhandler(429)
def rate_limit_exceeded(error):

    return jsonify({
        "error": (
            "Request limit reached. "
            "Please try again later."
        )
    }), 429


@app.errorhandler(500)
def internal_server_error(error):

    return jsonify({
        "error": "An internal server error occurred."
    }), 500


# ==========================================
# LOCAL APPLICATION STARTUP
# ==========================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=int(os.getenv("PORT", "5000")),

        debug=False
    )
