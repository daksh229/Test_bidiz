# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Setup & Run Guide
# ─────────────────────────────────────────────────────────────────────────────

# ── STEP 1: Clone / place these files ────────────────────────────────────────
#
#   your-project/
#   ├── server.py           ← FastAPI server  (Part 1)
#   ├── requirements.txt    ← Python deps     (Part 3)
#   ├── .env                ← secrets
#   └── frontend/
#       └── src/
#           └── gemini.js   ← updated file    (Part 2)

# ── STEP 2: Create .env in project root ──────────────────────────────────────
#
#   HF_TOKEN=hf_your_token_here
#   MODEL_ID=google/medgemma-4b-it
#
#   (in your frontend .env)
#   VITE_MEDGEMMA_SERVER_URL=http://localhost:8000

# ── STEP 3: Install Python dependencies ──────────────────────────────────────
#
#   pip install -r requirements.txt

# ── STEP 4: Accept MedGemma licence on HuggingFace ───────────────────────────
#
#   Go to: https://huggingface.co/google/medgemma-4b-it
#   Click "Agree and access repository"
#   (must be logged in with the same account as your HF_TOKEN)

# ── STEP 5: Start the FastAPI server ─────────────────────────────────────────
#
#   export HF_TOKEN=hf_your_token_here
#   uvicorn server:app --host 0.0.0.0 --port 8000
#
#   You will see:
#   ⏳ Loading google/medgemma-4b-it ...
#   ✅ Model loaded in 45.2s | GPU — NVIDIA ... | bfloat16 | 5.1 GB free
#   INFO:     Uvicorn running on http://0.0.0.0:8000

# ── STEP 6: Start your frontend ──────────────────────────────────────────────
#
#   cd frontend
#   npm run dev
#
#   Frontend runs on: http://localhost:3000
#   It calls FastAPI at: http://localhost:8000/v1/chat/completions

# ── STEP 7: Test the server directly (optional) ──────────────────────────────
#
#   curl -X POST http://localhost:8000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#       "messages": [{"role": "user", "content": "What is HCC?"}],
#       "max_tokens": 200
#     }'

# ── HEALTH CHECK ─────────────────────────────────────────────────────────────
#
#   curl http://localhost:8000/health
#   → {"status":"ok"}
#
#   curl http://localhost:8000/
#   → {"status":"ok","model":"google/medgemma-4b-it","device":"GPU ..."}
