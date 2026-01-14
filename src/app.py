from flask import Flask, request, jsonify
from rag import ask_question

app = Flask(__name__)
chat_history = []

@app.route("/query", methods=["POST"])
def query():
    data = request.get_json()
    question = data.get("question")
    if not question:
        return jsonify({"error": "Missing question"}), 400
    answer, sources = ask_question(question, chat_history)
    chat_history.append((question, answer))
    return jsonify({"answer": answer, "sources": sources})

@app.route("/")
def home():
    return "<h2>RAG Chatbot </h2><p>Send POST to /query</p>"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
