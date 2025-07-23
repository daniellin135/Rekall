from flask import Flask, request, jsonify
from context_engine import ContextEngine

app = Flask(__name__)
engine = ContextEngine()

@app.route('/add_session', methods=['POST'])
def add_session():
    data = request.json
    fid = data['face_id']
    text = data['text'] 
    result = engine.add_conversation_session(fid, text)
    return jsonify(result)

@app.route('/buffer', methods=['POST'])
def deprecated_buffer():
    return jsonify({"status": "deprecated"}), 410


@app.route('/summarize', methods=['POST'])
def deprecated_summarize():
    data = request.json
    fid = data['face_id']
    return jsonify(engine.get_context(fid))


@app.route('/context', methods=['POST'])
def get_context_api():
    data = request.json
    fid = data['face_id']
    return jsonify(engine.get_context(fid))


@app.route('/health', methods=['GET'])
def health():
    return "Context Engine is running", 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)