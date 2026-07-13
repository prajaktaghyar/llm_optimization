"""
app.py - Flask Web Server (KV-Cache Benchmark Only)
Run:  python app.py
Open: http://localhost:5000
"""
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from kv_cache import ModelConfig
from inference import InferenceEngine

print("Loading local model...")
config = ModelConfig(
    vocab_size=32000,
    d_model=256,
    n_heads=8,
    n_layers=4,
    d_ff=1024,
    max_seq_len=512,
    dropout=0.0,
    use_kv_cache=True,
)
engine = InferenceEngine(config=config)
print("Local model ready. Visit http://localhost:5000")

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def generate():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": 'Field "prompt" is required'}), 400

    max_new_tokens = max(1, min(int(data.get("max_new_tokens", 50)), 512))
    temperature   = max(0.0, min(float(data.get("temperature", 1.0)), 2.0))
    use_cache     = bool(data.get("use_cache", True))
    top_k         = max(1, min(int(data.get("top_k", 50)), config.vocab_size))

    try:
        text, metrics = engine.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            temperature=temperature,
            top_k=top_k,
        )
        return jsonify({"generated_text": text, "metrics": metrics.summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/benchmark", methods=["POST"])
def benchmark():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": 'Field "prompt" is required'}), 400

    max_new_tokens = max(1, min(int(data.get("max_new_tokens", 50)), 200))

    try:
        result = engine.benchmark(prompt=prompt, max_new_tokens=max_new_tokens)
        return jsonify({
            "cached":         result.cached.summary,
            "uncached":       result.uncached.summary,
            "speedup_ratio":  round(result.speedup_ratio, 2) if result.speedup_ratio else None,
            "flops_reduction": round(result.cached.flops_saved_pct, 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":     "ok",
        "backend":    "local",
        "llm_active": False,
        "device":     str(engine.device),
        "version":    "1.0.0",
    })


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "backend":      "local",
        "llm_active":   False,
        "vocab_size":   config.vocab_size,
        "d_model":      config.d_model,
        "n_heads":      config.n_heads,
        "n_layers":     config.n_layers,
        "d_ff":         config.d_ff,
        "max_seq_len":  config.max_seq_len,
        "use_kv_cache": config.use_kv_cache,
        "device":       str(engine.device),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
