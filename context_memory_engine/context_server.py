# flash server of the content engine
from flask import Flask, request, jsonify
from context_engine import ContextEngine

app = Flask(__name__)
engine = ContextEngine()

@app.route('/buffer', methods=['POST'])
def buffer_sentence():
    data = request.json
    face_id = data['face_id']
    sentence = data['sentence']
    engine.buffer_sentence(face_id, sentence)
    return jsonify({"status": "ok"})

@app.route('/summarize', methods=['POST'])
def summarize():
    data = request.json
    face_id = data['face_id']
    result = engine.summarize(face_id)
    return jsonify(result)

@app.route('/context', methods=['POST'])
def get_context():
    data = request.json
    face_id = data['face_id']
    ctx = engine.get_context(face_id)
    return jsonify(ctx)

@app.route('/health', methods=['GET'])
def health():
    return "Context Engine is running", 200

app.run(host='0.0.0.0', port=5000)
