# ================================================================
# app.py — OrthoScan AI Flask Backend
# Imports RL engine from rl.py — keep this file focused on HTTP
# ================================================================

import os, json
from datetime import datetime

import numpy as np
import requests as http_client
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ── Import the RL engine ─────────────────────────────────────────
from rl import (
    ReplayBuffer,
    RLTrainer,
    shape_doctor_reward,
    shape_recovery_reward,
    maybe_auto_train,
)

app = Flask(__name__)
CORS(app)

# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════
ANTHROPIC_API_KEY  = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL_PATH         = "model.h5"
META_PATH          = "class_indices.json"
RECOVERY_LOG_PATH  = "recovery_log.json"
UPLOAD_FOLDER      = "uploads"
IMG_SIZE           = 224

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ════════════════════════════════════════════════════════════════
# LOAD MODEL + CLASS METADATA
# ════════════════════════════════════════════════════════════════
model = load_model(MODEL_PATH)

if os.path.exists(META_PATH):
    with open(META_PATH) as f:
        meta = json.load(f)
    CLASS_INDICES = {k: v for k, v in meta.items() if k != "threshold"}
    IDX_TO_LABEL  = {v: k for k, v in CLASS_INDICES.items()}
    THRESHOLD     = meta.get("threshold", 0.5)
else:
    CLASS_INDICES = {"fractured": 0, "normal": 1}
    IDX_TO_LABEL  = {0: "fractured", 1: "normal"}
    THRESHOLD     = 0.5

print(f"✅ Model loaded  |  classes={CLASS_INDICES}  |  threshold={THRESHOLD}")

# ════════════════════════════════════════════════════════════════
# RL ENGINE  (single shared instances)
# ════════════════════════════════════════════════════════════════
buffer  = ReplayBuffer()
trainer = RLTrainer(
    model          = model,
    class_indices  = CLASS_INDICES,
    buffer         = buffer,
    model_path     = MODEL_PATH,
)

print(f"✅ RL engine ready  |  {len(buffer.labelled())} labelled episodes in buffer")

# ════════════════════════════════════════════════════════════════
# RECOVERY LOG HELPERS
# ════════════════════════════════════════════════════════════════
def load_recovery_log() -> list:
    if os.path.exists(RECOVERY_LOG_PATH):
        with open(RECOVERY_LOG_PATH) as f:
            return json.load(f)
    return []

def save_recovery_log(log: list):
    with open(RECOVERY_LOG_PATH, "w") as f:
        json.dump(log, f, indent=2)

# ════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return render_template("index.html")


# ── /predict ─────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Preprocess
    try:
        img       = load_img(filepath, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
    except Exception as e:
        return jsonify({"error": f"Cannot open image: {e}"}), 400

    raw_pred = float(model.predict(img_array, verbose=0)[0][0])

    if raw_pred >= THRESHOLD:
        predicted_idx = 1
        confidence    = raw_pred
    else:
        predicted_idx = 0
        confidence    = 1.0 - raw_pred

    label = IDX_TO_LABEL.get(predicted_idx, "unknown").capitalize()

    # Store episode in RL buffer (reward = None until doctor feedback)
    ep_id = buffer.add_episode({
        "image_path": filepath,
        "prediction": label,
        "confidence": round(float(confidence), 4),
        "raw_score":  round(raw_pred, 4),
        "threshold":  THRESHOLD,
    })

    print(f"PREDICT  {label} ({confidence*100:.1f}%)  raw={raw_pred:.4f}  ep={ep_id[-10:]}")

    return jsonify({
        "prediction":     label,
        "confidence":     round(float(confidence) * 100, 2),
        "raw_score":      round(raw_pred, 4),
        "threshold_used": THRESHOLD,
        "episode_id":     ep_id,
    })


# ── /feedback ────────────────────────────────────────────────────
@app.route("/feedback", methods=["POST"])
def feedback():
    """
    Body: { episode_id, correct (bool), doctor_name, notes }
    Assigns reward via rl.shape_doctor_reward() and
    optionally auto-triggers RL training.
    """
    data       = request.json or {}
    ep_id      = data.get("episode_id")
    correct    = data.get("correct")

    if correct is None or not ep_id:
        return jsonify({"error": "episode_id and correct (bool) are required"}), 400

    # Find episode to get its confidence
    labelled   = buffer.labelled() + buffer.unlabelled()
    ep         = next((e for e in labelled if e["id"] == ep_id), None)
    if ep is None:
        return jsonify({"error": "Episode not found"}), 404

    confidence = ep.get("confidence", 0.5)
    reward     = shape_doctor_reward(bool(correct), float(confidence))

    updated = buffer.assign_reward(
        ep_id       = ep_id,
        reward      = reward,
        feedback_by = data.get("doctor_name", "Doctor"),
        notes       = data.get("notes", ""),
    )

    # Auto-train hook
    maybe_auto_train(buffer, trainer)

    print(f"FEEDBACK  ep={ep_id[-10:]}  correct={correct}  reward={reward:+.2f}")

    return jsonify({
        "episode_id":  ep_id,
        "reward":      reward,
        "correct":     correct,
        "avg_reward":  buffer.avg_reward(),
        "message":     f"Reward {reward:+.2f} assigned. "
                       f"{'RL training may auto-trigger.' if len(buffer.labelled()) % 10 == 0 else ''}",
    })


# ── /rl/train ────────────────────────────────────────────────────
@app.route("/rl/train", methods=["POST"])
def rl_train():
    """Manually trigger RL fine-tuning in the background."""
    n = len(buffer.labelled())
    if n < 5:
        return jsonify({"error": f"Need ≥5 labelled episodes, have {n}"}), 400
    if trainer.is_training:
        return jsonify({"message": "Training already running"}), 202

    trainer.train_async()
    return jsonify({"message": f"RL training started with {n} labelled episodes"})


# ── /rl/status ───────────────────────────────────────────────────
@app.route("/rl/status", methods=["GET"])
def rl_status():
    """Return RL buffer stats for the dashboard."""
    return jsonify(buffer.stats())


# ── /recovery/log ────────────────────────────────────────────────
@app.route("/recovery/log", methods=["POST"])
def recovery_log():
    """
    Body: { patient_id, rom, pain, session_num, exercises_done, notes }
    Computes ROM-delta RL reward and applies it to the latest unlabelled episode.
    """
    data = request.json or {}
    log_data = load_recovery_log()

    entry = {
        "patient_id":     data.get("patient_id", "default"),
        "rom":            data.get("rom"),
        "pain":           data.get("pain"),
        "session_num":    data.get("session_num"),
        "exercises_done": data.get("exercises_done", []),
        "notes":          data.get("notes", ""),
        "timestamp":      datetime.now().isoformat(),
    }
    log_data.append(entry)
    save_recovery_log(log_data)

    # Compute recovery-based RL reward from ROM delta
    patient_sessions = [
        e for e in log_data
        if e.get("patient_id") == entry["patient_id"] and e.get("rom") is not None
    ]

    if len(patient_sessions) >= 2:
        prev_rom      = patient_sessions[-2]["rom"]
        curr_rom      = entry["rom"]
        rom_delta     = curr_rom - prev_rom
        rec_reward    = shape_recovery_reward(rom_delta)

        # Apply to latest unlabelled RL episode
        unlabelled = buffer.unlabelled()
        if unlabelled:
            last_ep = unlabelled[-1]
            buffer.assign_reward(
                ep_id       = last_ep["id"],
                reward      = rec_reward,
                feedback_by = "recovery_signal",
                notes       = f"ROM delta: {rom_delta:+.1f}°",
            )
            maybe_auto_train(buffer, trainer)

        return jsonify({
            "saved":            True,
            "rom_delta":        rom_delta,
            "recovery_reward":  rec_reward,
            "message":          f"ROM {rom_delta:+.1f}° → recovery reward {rec_reward:+.3f}",
        })

    return jsonify({"saved": True, "message": "First session — no delta yet"})


# ── /recovery/history ────────────────────────────────────────────
@app.route("/recovery/history", methods=["GET"])
def recovery_history():
    patient_id = request.args.get("patient_id", "default")
    all_logs   = load_recovery_log()
    patient    = [e for e in all_logs if e.get("patient_id") == patient_id]
    return jsonify({"history": patient, "count": len(patient)})


# ── /chat ────────────────────────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    """
    Proxy to Claude API server-side so the API key never touches the browser.
    Body: { message, history: [{role,content}], context: {...} }
    """
    if not ANTHROPIC_API_KEY:
        return jsonify({"error": "ANTHROPIC_API_KEY not set — run: export ANTHROPIC_API_KEY=sk-..."}), 500

    data    = request.json or {}
    message = data.get("message", "").strip()
    history = data.get("history", [])
    ctx     = data.get("context", {})

    if not message:
        return jsonify({"error": "Empty message"}), 400

    # Build a system prompt injected with live patient data
    system_prompt = f"""You are OrthoScan AI, an expert medical assistant specialising in orthopaedics, tibia fracture rehabilitation, and physiotherapy. You are embedded in a real-time clinical monitoring system.

LIVE PATIENT DATA (from sensors and AI analysis):
  Fracture scan result : {ctx.get('scan_result', 'Unknown')}
  AI model confidence  : {ctx.get('confidence', '—')}%
  Current knee ROM     : {ctx.get('rom', '—')}° (target: 135°)
  Average pain level   : {ctx.get('pain', '—')} / 10
  Sessions completed   : {ctx.get('sessions_done', '—')} of {ctx.get('sessions_total', '—')}
  Sensor status        : {ctx.get('sensor_status', 'Unknown')}

YOUR GUIDELINES:
- Tailor every answer to THIS patient's specific data above
- Reference their exact ROM, pain score, and scan result naturally
- Suggest exercises appropriate for their current ROM
- Flag any red-flag symptoms and advise seeking immediate care
- Keep answers to 2–4 short, clear paragraphs
- Use plain language — avoid heavy jargon
- Always end clinical recommendations with: "Please confirm with your doctor or physiotherapist before making any changes to your rehab plan."
- You have access to real-time flex sensor data from an Arduino. When discussing movement, reference the patient's actual measured angle."""

    messages = history[-10:] + [{"role": "user", "content": message}]

    try:
        resp = http_client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key":         ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "Content-Type":      "application/json",
            },
            json={
                "model":      "claude-sonnet-4-20250514",
                "max_tokens": 1024,
                "system":     system_prompt,
                "messages":   messages,
            },
            timeout=30,
        )
        resp.raise_for_status()
        result = resp.json()
        reply  = result["content"][0]["text"]

        return jsonify({
            "reply":         reply,
            "model":         result.get("model"),
            "input_tokens":  result["usage"]["input_tokens"],
            "output_tokens": result["usage"]["output_tokens"],
        })

    except http_client.exceptions.Timeout:
        return jsonify({"error": "Claude API timed out — try again"}), 504
    except http_client.exceptions.HTTPError as e:
        return jsonify({"error": f"Claude API error {e.response.status_code}"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ════════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n🦴  OrthoScan AI")
    print(f"   Model      : {MODEL_PATH}")
    print(f"   Classes    : {CLASS_INDICES}")
    print(f"   Threshold  : {THRESHOLD}")
    print(f"   RL buffer  : {len(buffer.labelled())} labelled / {buffer.stats()['total_episodes']} total")
    print(f"   Claude API : {'✅ Key set' if ANTHROPIC_API_KEY else '⚠️  Not set — export ANTHROPIC_API_KEY=...'}\n")
    app.run(debug=True, port=5000)
