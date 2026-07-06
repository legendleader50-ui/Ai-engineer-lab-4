from flask import Flask, request, jsonify, render_template
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

app = Flask(__name__)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

@app.route("/")
def index():
    # Renders the UI from templates/index.html
    return render_template("index.html")

@app.route("/api/response", methods=["POST"])
def generate_response():
    data = request.json
    if not data:
        return jsonify({"error": "No JSON data provided"}), 400
        
    user_message = data.get("message", "")
    
    system_prompt = """You are an AI assistant. You must respond ONLY in strict JSON format with the exact following keys:
{
  "answer": "Your detailed answer",
  "confidence": 0.95,
  "source_ids": ["doc_id1", "doc_id2"],
  "action": "Next suggested action"
}"""

    api_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=api_messages,
            response_format={"type": "json_object"}
        )

        content = response.choices[0].message.content
        result = json.loads(content)

        return jsonify({
            "answer": result.get("answer", "No answer provided"),
            "confidence": float(result.get("confidence", 0.0)),
            "source_ids": result.get("source_ids", []),
            "action": result.get("action", "none")
        })
    except json.JSONDecodeError:
        return jsonify({"error": "Failed to parse JSON from LLM response."}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)