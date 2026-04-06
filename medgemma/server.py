# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — FastAPI Server for MedGemma 4b-it
# ─────────────────────────────────────────────────────────────────────────────
# Run:  uvicorn server:app --host 0.0.0.0 --port 8000 --reload
# ─────────────────────────────────────────────────────────────────────────────

import os
import gc
import time
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
 
# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL_ID  = os.getenv("MODEL_ID", "google/medgemma-4b-it")
HF_TOKEN  = os.getenv("HF_TOKEN", "")          # your HuggingFace token
MAX_TOKENS_DEFAULT = 4000

# ─────────────────────────────────────────────────────────────────────────────
# APP + CORS
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="MedGemma Local API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # tighten in production e.g. ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL AT STARTUP — runs once, stays in memory
# ─────────────────────────────────────────────────────────────────────────────
print(f"⏳ Loading {MODEL_ID} ...")
t0 = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    token=HF_TOKEN or None,
    trust_remote_code=True,
)

if torch.cuda.is_available():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=HF_TOKEN or None,
        trust_remote_code=True,
    )
    device_info = (
        f"GPU — {torch.cuda.get_device_name(0)} | "
        f"bfloat16 | "
        f"{torch.cuda.mem_get_info(0)[0]/1e9:.1f} GB free"
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        device_map="cpu",
        token=HF_TOKEN or None,
        trust_remote_code=True,
    )
    device_info = "CPU — float32 (slow)"

model.eval()
elapsed = time.perf_counter() - t0
print(f"✅ Model loaded in {elapsed:.1f}s | {device_info}")


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST / RESPONSE SCHEMAS  (OpenAI-compatible)
# ─────────────────────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str               # "user" | "assistant" | "system"
    content: str

class ChatRequest(BaseModel):
    model: Optional[str]    = MODEL_ID
    messages: List[Message]
    max_tokens: Optional[int] = MAX_TOKENS_DEFAULT
    temperature: Optional[float] = 0.1
    stream: Optional[bool] = False

class ChatResponseMessage(BaseModel):
    role: str
    content: str

class ChatResponseChoice(BaseModel):
    index: int
    message: ChatResponseMessage
    finish_reason: str

class ChatResponse(BaseModel):
    id: str
    object: str
    model: str
    choices: List[ChatResponseChoice]


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPER
# ─────────────────────────────────────────────────────────────────────────────
def _run_inference(messages: List[Message], max_new_tokens: int, temperature: float) -> str:
    msg_dicts = [{"role": m.role, "content": m.content} for m in messages]

    # Apply chat template if available
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        encoded = tokenizer.apply_chat_template(
            msg_dicts,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        if isinstance(encoded, torch.Tensor):
            input_ids = encoded
            attention_mask = torch.ones_like(input_ids)
        else:
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    else:
        prompt   = "\n".join(f"{m['role']}: {m['content']}" for m in msg_dicts)
        encoded  = tokenizer(prompt, return_tensors="pt")
        input_ids      = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))

    # Move to model device
    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_ids      = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    elapsed = time.perf_counter() - t0
    tokens_out = outputs.shape[-1] - input_ids.shape[-1]
    print(f"⚡ Generated {tokens_out} tokens in {elapsed:.1f}s ({tokens_out/elapsed:.1f} tok/s)")

    raw = tokenizer.decode(
        outputs[0][input_ids.shape[-1]:],
        skip_special_tokens=True,
    )

    # Cleanup
    del outputs, input_ids, attention_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return raw.strip()


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status": "ok",
        "model":  MODEL_ID,
        "device": device_info,
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    try:
        response_text = _run_inference(
            messages       = request.messages,
            max_new_tokens = request.max_tokens or MAX_TOKENS_DEFAULT,
            temperature    = request.temperature or 0.1,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        id      = f"medgemma-{int(time.time())}",
        object  = "chat.completion",
        model   = MODEL_ID,
        choices = [
            ChatResponseChoice(
                index         = 0,
                message       = ChatResponseMessage(role="assistant", content=response_text),
                finish_reason = "stop",
            )
        ],
    )
