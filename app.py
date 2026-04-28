import os
import base64
import json
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from google import genai
from google.genai import types
from dotenv import load_dotenv, find_dotenv

# Auto-load .env file if present
load_dotenv(find_dotenv())

app = Flask(__name__)
CORS(app)

# Initialize Gemini client (FREE API - 1500 requests/day)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def get_image_media_type(filename):
    """Get media type based on file extension."""
    ext = filename.lower().split(".")[-1]
    media_types = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
    }
    return media_types.get(ext, "image/jpeg")


def correct_paper_with_ai(image_path, media_type, answer_key, subject, total_marks):
    """
    Use FREE Google Gemini to:
    1. Read handwritten answers from the image
    2. Compare them with the answer key
    3. Return corrections, marks, and feedback
    """
    if not client:
        raise ValueError("GEMINI_API_KEY is not set. Please add it to your .env file.")

    prompt = f"""You are an expert teacher and paper corrector. You have been given a student's handwritten answer sheet image.

SUBJECT: {subject}
TOTAL MARKS: {total_marks}

ANSWER KEY PROVIDED BY TEACHER:
{answer_key}

Your tasks:
1. READ the student's handwritten answers from the image carefully (handle messy handwriting)
2. COMPARE each answer with the answer key
3. GRADE each question
4. PROVIDE detailed feedback

Return your response as a JSON object with this exact structure:
{{
  "student_answers_read": [
    {{"question_number": 1, "student_answer": "what you read from handwriting", "confidence": "high/medium/low"}}
  ],
  "corrections": [
    {{
      "question_number": 1,
      "student_answer": "what student wrote",
      "correct_answer": "from answer key",
      "marks_awarded": 0,
      "max_marks": 0,
      "is_correct": true,
      "feedback": "specific feedback for this answer",
      "partial_credit": false
    }}
  ],
  "summary": {{
    "total_marks_awarded": 0,
    "total_marks_possible": {total_marks},
    "percentage": 0,
    "grade": "A/B/C/D/F",
    "overall_feedback": "comprehensive feedback paragraph",
    "strengths": ["list of what student did well"],
    "areas_to_improve": ["list of areas needing improvement"],
    "handwriting_note": "comment on handwriting quality if relevant"
  }}
}}

Return ONLY valid JSON. No markdown, no extra text. Be accurate, fair, and encouraging.
If handwriting is unclear, note it but try your best to read it."""

    with open(image_path, "rb") as f:
        image_data = f.read()

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=image_data, mime_type=media_type),
            ],
        )
    except Exception as api_error:
        raise ValueError(f"API Error: {str(api_error)}. Check your internet connection and API key validity.")

    response_text = response.text.strip()

    # Clean up JSON if wrapped in markdown
    if "```json" in response_text:
        response_text = response_text.split("```json")[1].split("```")[0].strip()
    elif "```" in response_text:
        response_text = response_text.split("```")[1].split("```")[0].strip()

    result = json.loads(response_text)
    return result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/correct", methods=["POST"])
def correct_paper():
    """Main endpoint to correct a student's paper."""
    try:
        subject = request.form.get("subject", "General")
        total_marks = int(request.form.get("total_marks", 100))
        answer_key = request.form.get("answer_key", "")

        if not answer_key:
            return jsonify({"error": "Answer key is required"}), 400

        if "paper_image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["paper_image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        filename = file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        media_type = get_image_media_type(filename)

        result = correct_paper_with_ai(filepath, media_type, answer_key, subject, total_marks)

        os.remove(filepath)

        return jsonify({"success": True, "result": result})

    except json.JSONDecodeError as e:
        return jsonify({"error": f"Failed to parse AI response: {str(e)}"}), 500
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    api_key = os.environ.get("GEMINI_API_KEY")
    return jsonify(
        {
            "status": "healthy",
            "api_key_configured": bool(api_key),
            "model": "gemini-2.5-flash (FREE)",
        }
    )


if __name__ == "__main__":
    print("🎓 Paper Corrector App Starting...")
    print("📌 Open http://localhost:5000 in your browser")
    if not os.environ.get("GEMINI_API_KEY"):
        print("⚠️  WARNING: GEMINI_API_KEY not set!")
        print("   Get your FREE key at: https://aistudio.google.com/apikey")
        print("   Then add it to your .env file: GEMINI_API_KEY=your_key_here")
    app.run(debug=False, port=5000)
