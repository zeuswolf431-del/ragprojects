"""
Flask RAG Application - Chat with your PDF
==========================================
Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from rag_engine import rag

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-change-me")
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {"pdf"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Only PDF files are allowed"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        result = rag.process_pdf(filepath)
        if not result["success"]:
            return jsonify(result), 400

        session["pdf_loaded"] = True
        session["pdf_name"] = result["filename"]
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"success": False, "error": "Question is required"}), 400

    if not session.get("pdf_loaded"):
        return jsonify(
            {
                "success": False,
                "error": "Please upload a PDF first.",
            }
        ), 400

    try:
        result = rag.generate_answer(question)
        return jsonify({"success": True, **result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/status")
def status():
    return jsonify(
        {
            "pdf_loaded": session.get("pdf_loaded", False),
            "pdf_name": session.get("pdf_name", None),
            "chunks": len(rag.chunks),
            "has_groq": bool(os.getenv("GROQ_API_KEY")),
        }
    )


if __name__ == "__main__":
    print("=" * 60)
    print("  RAG PDF Chat – Flask App")
    print("  Open http://127.0.0.1:5000 in your browser")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
