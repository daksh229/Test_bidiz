import gc
import json
import re
import time

from logger_config import get_logger
from config import SYSTEM_PROMPT, _FIELD_MAP

logger = get_logger("inference")

# ── Optional imports ───────────────────────────────────────────────────────────
try:
    import torch
except ImportError:
    torch = None


# ─────────────────────────────────────────────────────────────────────────────
# JSON PARSING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _norm(k):
    """Normalise key: lowercase, strip all non-alphanumeric."""
    return re.sub(r"[^a-z0-9]", "", k.lower())


def _remap_to_schema(raw_parsed):
    """
    Accept any JSON the model returns and remap into our fixed schema.
    Handles:
      1. Our schema:   {"report": {"technique":..., "findings": {...}}}
      2. Model's flat: {"technique":..., "findings": {...}, "impression":...}
      3. Model's free: any arbitrary keys at any nesting level
    """
    if "report" in raw_parsed and isinstance(raw_parsed["report"], dict):
        return raw_parsed

    def _str(v):
        if v is None:
            return ""
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            return "\n".join(str(i) for i in v)
        if isinstance(v, dict):
            return json.dumps(v)
        return str(v)

    raw_tech = raw_parsed.get("technique", "")
    if isinstance(raw_tech, dict):
        parts = []
        if raw_tech.get("details"):
            parts.append(raw_tech["details"])
        if raw_tech.get("scanner_type"):
            parts.append(f"Scanner: {raw_tech['scanner_type']}")
        if raw_tech.get("field_strength"):
            parts.append(f"Field strength: {raw_tech['field_strength']}")
        if raw_tech.get("contrast_agent"):
            parts.append(f"Contrast: {raw_tech['contrast_agent']}")
        if raw_tech.get("sequences_performed"):
            seqs = raw_tech["sequences_performed"]
            parts.append("Sequences: " + (", ".join(seqs) if isinstance(seqs, list) else str(seqs)))
        technique = ". ".join(parts)
    else:
        technique = _str(raw_tech)

    comparison = _str(raw_parsed.get("comparison", ""))
    impression = _str(raw_parsed.get("impression", ""))

    study_name = _str(raw_parsed.get("study_name", ""))
    if study_name and study_name not in technique:
        technique = (study_name + ". " + technique).strip(". ")

    recs = _str(raw_parsed.get("recommendations", ""))
    if recs:
        sep = "\n" if impression else ""
        impression = impression + sep + "Recommendations: " + recs

    raw_findings = raw_parsed.get("findings", {})
    findings = {}
    for raw_key, val in raw_findings.items():
        normed     = _norm(raw_key)
        schema_key = _FIELD_MAP.get(normed) or _FIELD_MAP.get(raw_key.lower().replace(" ", "_"))
        if schema_key and schema_key not in findings:
            findings[schema_key] = _str(val) or "Not mentioned."

    findings.setdefault("liverFatQuantification", "Not assessed on this examination.")
    findings.setdefault("liverIronQuantification", "Not assessed on this examination.")
    findings.setdefault("liverStiffness",          "Not assessed on this examination.")
    findings.setdefault("uterus",      "Not applicable.")
    findings.setdefault("cervix",      "Not applicable.")
    findings.setdefault("rightAdnexa", "Not applicable.")
    findings.setdefault("leftAdnexa",  "Not applicable.")
    findings.setdefault("oRadsScore",  "Not applicable.")
    findings.setdefault("recistAssessment", "Not mentioned.")

    return {
        "report": {
            "technique":  technique,
            "comparison": comparison,
            "impression": impression,
            "findings":   findings,
        }
    }


def _strip_placeholders(parsed):
    """Remove literal template leftovers the model echoed back."""
    findings = parsed.get("report", {}).get("findings", {})
    for k, v in findings.items():
        if isinstance(v, str) and v.strip().lower() in ("string", ""):
            findings[k] = "—"
    return parsed


def _parse_json_output(raw):
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip()
    clean = re.sub(r"```\s*$", "", clean).strip()
    if '"box_2d"' in clean or ('"label"' in clean and '"report"' not in clean):
        logger.warning("Model returned grounding/bounding-box output — not a report JSON")
        return None, "MODEL_GROUNDING_OUTPUT:" + raw
    m = re.search(r'\{[\s\S]*\}', clean)
    if m:
        candidate = m.group()
        try:
            parsed   = json.loads(candidate)
            remapped = _remap_to_schema(parsed)
            return _strip_placeholders(remapped), raw
        except json.JSONDecodeError:
            repaired = re.sub(
                r'("impression"\s*:\s*")([\s\S]*?)("\s*,\s*"findings")',
                lambda x: (
                    x.group(1)
                    + x.group(2).replace("\r\n", "\\n").replace("\n", "\\n")
                    + x.group(3)
                ),
                candidate, count=1,
            )
            try:
                parsed   = json.loads(repaired)
                remapped = _remap_to_schema(parsed)
                return _strip_placeholders(remapped), raw
            except json.JSONDecodeError:
                logger.warning("JSON parse failed even after repair attempt")
    else:
        logger.warning("No JSON object found in model output (len=%d)", len(raw))
    return None, raw


def _looks_truncated_json(raw):
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip()
    i = clean.find("{")
    if i == -1:
        return False
    c = clean[i:]
    return c.count("{") > c.count("}")


# ─────────────────────────────────────────────────────────────────────────────
# GGUF INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def generate_report_gguf(llm, raw_report, max_new_tokens=1024, temperature=0.1):
    prompt = (
        "<start_of_turn>user\n"
        + SYSTEM_PROMPT
        + "\n\nMode: CHECKER\nInput Report:\n"
        + raw_report
        + "<end_of_turn>\n<start_of_turn>model\n"
    )
    logger.info("GGUF inference started | max_tokens=%d temp=%.2f", max_new_tokens, temperature)
    t0 = time.perf_counter()

    output = llm(
        prompt,
        max_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else 0.0,
        repeat_penalty=1.1,
        stop=["<end_of_turn>", "<eos>"],
        echo=False,
    )

    elapsed     = time.perf_counter() - t0
    tokens_out  = output["usage"]["completion_tokens"]
    tps         = tokens_out / elapsed if elapsed > 0 else 0
    speed_str   = f"{tokens_out} tokens  |  {elapsed:.1f}s  |  {tps:.1f} tok/s"
    logger.info("GGUF inference done | %s", speed_str)

    result, raw = _parse_json_output(output["choices"][0]["text"])
    return result, raw, speed_str


# ─────────────────────────────────────────────────────────────────────────────
# ORIGINAL MEDGEMMA TRANSFORMERS INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def generate_report_medgemma(model, tokenizer, raw_report, max_new_tokens=1024, temperature=0.1):
    logger.info("MedGemma inference started | max_tokens=%d temp=%.2f", max_new_tokens, temperature)

    messages = [
        {"role": "user", "content": f"{SYSTEM_PROMPT}\n\nMode: CHECKER\nInput Report:\n{raw_report}"}
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        encoded = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        )
    else:
        prompt  = f"{SYSTEM_PROMPT}\n\nMode: CHECKER\nInput Report:\n{raw_report}\n\nJSON:"
        encoded = tokenizer(prompt, return_tensors="pt")

    if hasattr(encoded, "input_ids"):
        input_ids      = encoded.input_ids
        attention_mask = encoded.get("attention_mask", None)
    else:
        input_ids      = encoded
        attention_mask = None

    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_ids = input_ids.to(device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    else:
        attention_mask = torch.ones_like(input_ids)

    # ── GPU timing via CUDA events (accurate for RTX 4060) ───────────────────
    use_cuda_timing = torch.cuda.is_available() and device.type == "cuda"
    if use_cuda_timing:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event   = torch.cuda.Event(enable_timing=True)
        start_event.record()
        vram_before = torch.cuda.memory_allocated() / 1e9

    wall_t0 = time.perf_counter()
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
    wall_elapsed = time.perf_counter() - wall_t0
    tokens_out   = outputs.shape[-1] - input_ids.shape[-1]
    wall_tps     = tokens_out / wall_elapsed if wall_elapsed > 0 else 0

    if use_cuda_timing:
        end_event.record()
        torch.cuda.synchronize()
        gpu_ms    = start_event.elapsed_time(end_event)
        gpu_tps   = tokens_out / (gpu_ms / 1000) if gpu_ms > 0 else 0
        vram_peak = torch.cuda.max_memory_allocated() / 1e9
        vram_now  = torch.cuda.memory_allocated() / 1e9
        gpu_name  = torch.cuda.get_device_name(0)
        logger.info(
            "GPU inference (RTX) | %dms | %d tokens | %.1f tok/s | GPU: %s",
            int(gpu_ms), tokens_out, gpu_tps, gpu_name,
        )
        logger.info(
            "VRAM: before=%.2f GB  peak=%.2f GB  after=%.2f GB",
            vram_before, vram_peak, vram_now,
        )
        speed_str = (
            f"{tokens_out} tokens  |  GPU {int(gpu_ms)}ms ({gpu_tps:.1f} tok/s)  "
            f"|  wall {wall_elapsed:.1f}s  |  VRAM peak {vram_peak:.2f} GB"
        )
    else:
        logger.info("CPU inference | %.1fs | %d tokens | %.1f tok/s", wall_elapsed, tokens_out, wall_tps)
        speed_str = f"{tokens_out} tokens  |  {wall_elapsed:.1f}s  |  {wall_tps:.1f} tok/s"

    raw = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)

    del outputs, input_ids, attention_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    result, raw_out = _parse_json_output(raw)
    return result, raw_out, speed_str


# ─────────────────────────────────────────────────────────────────────────────
# BIOGPT INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def _biogpt_extract_section(model, tokenizer, section_prompt, max_new_tokens=150):
    """Run one BioGPT completion and return the first generated line."""
    cpu    = torch.device("cpu")
    inputs = tokenizer(
        section_prompt, return_tensors="pt", truncation=True, max_length=900
    )
    inputs = {k: v.to(cpu) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )
    del outputs, inputs
    first_line = text.strip().split("\n")[0].strip()
    return first_line or "Not mentioned."


def generate_report_biogpt(model, tokenizer, raw_report, max_new_tokens=512, temperature=0.1):
    """
    BioGPT is a biomedical completion model (GPT-2 style), not instruction-following.
    Strategy: one focused completion per section, assembled into schema directly.
    """
    logger.info("BioGPT inference started — running 17 section extractions on CPU")
    report_head = raw_report[:2000]
    t0 = time.perf_counter()

    def extract(label):
        return _biogpt_extract_section(model, tokenizer, f"{report_head}\n{label}:")

    technique   = extract("TECHNIQUE")
    comparison  = extract("COMPARISON")
    impression  = extract("IMPRESSION")
    liver       = extract("LIVER")
    spleen      = extract("SPLEEN")
    pancreas    = extract("PANCREAS")
    kidneys     = extract("KIDNEYS AND URETERS")
    bowel       = extract("BOWEL")
    vessels     = extract("VASCULATURE")
    lymph_nodes = extract("LYMPH NODES")
    bones       = extract("BONES")
    biliary     = extract("BILIARY AND GALLBLADDER")
    adrenals    = extract("ADRENAL GLANDS")
    pelvis      = extract("PELVIS AND BLADDER")
    peritoneum  = extract("PERITONEUM AND RETROPERITONEUM")
    lower_chest = extract("LOWER CHEST")
    abd_wall    = extract("ABDOMINAL WALL")

    elapsed   = time.perf_counter() - t0
    tokens_est = 150 * 17
    tps        = tokens_est / elapsed if elapsed > 0 else 0
    speed_str  = f"~{tokens_est} tokens  |  {elapsed:.1f}s  |  {tps:.1f} tok/s (CPU)"
    logger.info("BioGPT inference done | %s", speed_str)
    gc.collect()

    result = {
        "report": {
            "technique":  technique,
            "comparison": comparison,
            "impression": impression,
            "findings": {
                "lowerChest":                lower_chest,
                "liver":                     liver,
                "liverFatQuantification":    "Not assessed on this CT examination.",
                "liverIronQuantification":   "Not assessed on this CT examination.",
                "liverStiffness":            "Not assessed on this CT examination.",
                "biliary":                   biliary,
                "spleen":                    spleen,
                "pancreas":                  pancreas,
                "adrenalGlands":             adrenals,
                "kidneysUreters":            kidneys,
                "bowel":                     bowel,
                "peritoneumRetroperitoneum": peritoneum,
                "recistAssessment":          "Not mentioned.",
                "lymphNodes":                lymph_nodes,
                "pelvicOrgansBladder":       pelvis,
                "uterus":                    "Not applicable.",
                "cervix":                    "Not applicable.",
                "rightAdnexa":               "Not applicable.",
                "leftAdnexa":                "Not applicable.",
                "oRadsScore":                "Not applicable.",
                "vessels":                   vessels,
                "bones":                     bones,
                "abdominalWall":             abd_wall,
            }
        }
    }
    return result, "", speed_str


# ─────────────────────────────────────────────────────────────────────────────
# GEMINI STREAMING INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def generate_report_gemini_stream(api_key, model_name, raw_report,
                                   max_new_tokens=1024, temperature=0.1):
    from google import genai
    logger.info("Gemini streaming inference started | model=%s max_tokens=%d",
                model_name, max_new_tokens)
    t0 = time.perf_counter()
    try:
        client = genai.Client(api_key=api_key)
        prompt = SYSTEM_PROMPT + "\n\nMode: CHECKER\nInput Report:\n" + raw_report
        stream = client.models.generate_content_stream(
            model=model_name,
            contents=prompt,
            config={
                "temperature": temperature,
                "max_output_tokens": max_new_tokens,
                "response_mime_type": "application/json",
            },
        )
        parts = []
        for chunk in stream:
            t = getattr(chunk, "text", None)
            if t:
                parts.append(t)
                yield {"type": "chunk", "text": t}

        raw    = "".join(parts)
        elapsed = time.perf_counter() - t0
        logger.info("Gemini response complete | %.1fs | %d chars", elapsed, len(raw))

        parsed, _ = _parse_json_output(raw)
        if parsed:
            yield {"type": "done", "result": parsed, "raw": raw}
            return
        if _looks_truncated_json(raw):
            logger.warning("Gemini output appears truncated — increase Max New Tokens")
            yield {"type": "done", "result": None,
                   "raw": "MODEL_OUTPUT_TRUNCATED:Output cut off. Increase Max New Tokens.\n" + raw}
            return
        yield {"type": "done", "result": None, "raw": raw}

    except Exception as e:
        err = str(e)
        if "RESOURCE_EXHAUSTED" in err or "429" in err:
            mx   = re.search(r"retry in\s+([0-9.]+)s", err, flags=re.IGNORECASE)
            hint = f" Retry after ~{int(float(mx.group(1)))}s." if mx else ""
            logger.warning("Gemini quota exceeded.%s", hint)
            yield {"type": "done", "result": None, "raw": f"GEMINI_QUOTA_EXCEEDED:{hint}\n{err}"}
            return
        logger.error("Gemini API error: %s", err)
        yield {"type": "done", "result": None, "raw": f"GEMINI_API_ERROR:{err}"}
