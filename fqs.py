import gc
import json
import re
import time

import streamlit as st

from logger_config import get_logger

logger = get_logger("fqs")

# ── Optional imports ───────────────────────────────────────────────────────────
try:
    import torch
except ImportError:
    torch = None


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_fqs_prompt(clinical_scenario, clinical_question, report_text,
                     domain_a_name, domain_a_weight,
                     domain_b_name, domain_b_weight,
                     domain_c_name, domain_c_weight):
    return (
        "You are an AI assistant specialized in evaluating radiology reports.\n"
        "Analyze the following report. **All scores MUST be on a 0-100 scale.**\n\n"
        f"Clinical Scenario: {clinical_scenario}\n"
        f"Clinical Question/Indication: {clinical_question}\n\n"
        f"Radiology Report Text:\n\"\"\"{report_text}\"\"\"\n\n"
        "**Your task is to generate a JSON object strictly conforming to the FQS schema below.**\n\n"
        "Domain definitions for this evaluation:\n"
        f"  - Domain A: {domain_a_name} (weight: {domain_a_weight})\n"
        f"  - Domain B: {domain_b_name} (weight: {domain_b_weight})\n"
        f"  - Domain C: {domain_c_name} (weight: {domain_c_weight})\n\n"
        "Weights must sum to 1.0. Score each domain 0-100. "
        f"totalFQS = round(domainA.score * {domain_a_weight} + domainB.score * {domain_b_weight} + domainC.score * {domain_c_weight}).\n\n"
        "CRITICAL OUTPUT FORMAT:\n"
        "- Your ENTIRE response must be ONE valid JSON object starting with { and ending with }\n"
        "- DO NOT output markdown fences, plain text, or any characters before { or after }\n\n"
        'Use this exact JSON structure:\n'
        '{"summary":{"strengths":"string","areasForImprovement":"string"},'
        '"foundationalQualityScore":{"totalFQS":0,'
        '"domainA":{"score":0,"weight":0.0,"comment":"string"},'
        '"domainB":{"score":0,"weight":0.0,"comment":"string"},'
        '"domainC":{"score":0,"weight":0.0,"comment":"string"}}}\n\n'
        "Rules:\n"
        "- Replace all string/number placeholders with actual evaluated content.\n"
        "- scores and totalFQS must be integers 0-100.\n"
        "- weights must be the exact floats provided above.\n"
        "- Start your response with { — no other character before it."
    )


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT PARSER
# ─────────────────────────────────────────────────────────────────────────────
def _parse_fqs_output(raw):
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip()
    clean = re.sub(r"```\s*$", "", clean).strip()
    m = re.search(r'\{[\s\S]*\}', clean)
    if m:
        try:
            parsed = json.loads(m.group())
            if "summary" in parsed and "foundationalQualityScore" in parsed:
                return parsed, None
        except json.JSONDecodeError:
            logger.warning("FQS JSON parse failed for output (len=%d)", len(raw))
    return None, raw


# ─────────────────────────────────────────────────────────────────────────────
# SCORING — GEMINI
# ─────────────────────────────────────────────────────────────────────────────
def score_report_gemini(api_key, model_name, prompt, max_new_tokens=1500, temperature=0.1):
    from google import genai
    logger.info("FQS scoring via Gemini | model=%s", model_name)
    t0 = time.perf_counter()
    try:
        client   = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={
                "temperature": temperature,
                "max_output_tokens": max_new_tokens,
                "response_mime_type": "application/json",
            },
        )
        elapsed = time.perf_counter() - t0
        raw     = response.text
        logger.info("Gemini FQS response | %.1fs | %d chars", elapsed, len(raw))
        parsed, err = _parse_fqs_output(raw)
        if parsed:
            logger.info("FQS totalFQS=%s", parsed.get("foundationalQualityScore", {}).get("totalFQS"))
        return parsed, err or raw
    except Exception as e:
        err = str(e)
        if "RESOURCE_EXHAUSTED" in err or "429" in err:
            logger.warning("Gemini quota exceeded during FQS scoring")
            return None, f"GEMINI_QUOTA_EXCEEDED:{err}"
        logger.error("Gemini FQS error: %s", err)
        return None, f"GEMINI_API_ERROR:{err}"


# ─────────────────────────────────────────────────────────────────────────────
# SCORING — GGUF
# ─────────────────────────────────────────────────────────────────────────────
def score_report_gguf(llm, prompt, max_new_tokens=1500, temperature=0.1):
    full_prompt = (
        "<start_of_turn>user\n"
        + prompt
        + "<end_of_turn>\n<start_of_turn>model\n"
    )
    logger.info("FQS scoring via GGUF | max_tokens=%d temp=%.2f", max_new_tokens, temperature)
    t0 = time.perf_counter()
    output = llm(
        full_prompt,
        max_tokens=max_new_tokens,
        temperature=temperature if temperature > 0 else 0.0,
        repeat_penalty=1.1,
        stop=["<end_of_turn>", "<eos>"],
        echo=False,
    )
    elapsed    = time.perf_counter() - t0
    tokens_out = output["usage"]["completion_tokens"]
    tps        = tokens_out / elapsed if elapsed > 0 else 0
    speed_str  = f"{tokens_out} tokens  |  {elapsed:.1f}s  |  {tps:.1f} tok/s"
    logger.info("GGUF FQS done | %s", speed_str)
    parsed, err = _parse_fqs_output(output["choices"][0]["text"])
    if parsed:
        logger.info("FQS totalFQS=%s", parsed.get("foundationalQualityScore", {}).get("totalFQS"))
    return parsed, err, speed_str


# ─────────────────────────────────────────────────────────────────────────────
# SCORING — MEDGEMMA TRANSFORMERS
# ─────────────────────────────────────────────────────────────────────────────
def score_report_medgemma(model, tokenizer, prompt, max_new_tokens=1500, temperature=0.1):
    logger.info("FQS scoring via MedGemma Transformers | max_tokens=%d", max_new_tokens)
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        encoded = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        )
    else:
        encoded = tokenizer(prompt + "\n\nJSON:", return_tensors="pt")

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
            "GPU FQS inference | %dms | %d tokens | %.1f tok/s | %s",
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
        logger.info("CPU FQS inference | %.1fs | %d tokens | %.1f tok/s", wall_elapsed, tokens_out, wall_tps)
        speed_str = f"{tokens_out} tokens  |  {wall_elapsed:.1f}s  |  {wall_tps:.1f} tok/s"

    raw = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)

    del outputs, input_ids, attention_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    parsed, err = _parse_fqs_output(raw)
    if parsed:
        logger.info("FQS totalFQS=%s", parsed.get("foundationalQualityScore", {}).get("totalFQS"))
    return parsed, err, speed_str


# ─────────────────────────────────────────────────────────────────────────────
# RENDERER
# ─────────────────────────────────────────────────────────────────────────────
def _score_color(score):
    if score >= 80:
        return "#10b981"   # green
    elif score >= 60:
        return "#f59e0b"   # amber
    return "#ef4444"       # red


def render_fqs_result(fqs_data, domain_names):
    fqs   = fqs_data.get("foundationalQualityScore", {})
    total = fqs.get("totalFQS", 0)
    da    = fqs.get("domainA", {})
    db    = fqs.get("domainB", {})
    dc    = fqs.get("domainC", {})
    summ  = fqs_data.get("summary", {})

    total_color = _score_color(total)

    st.markdown(
        f"""
        <div style='text-align:center;padding:1.5rem 0 1rem 0;'>
          <div style='font-family:DM Mono,monospace;font-size:0.7rem;letter-spacing:2px;
                      text-transform:uppercase;color:#64748b;margin-bottom:0.4rem;'>
            Foundational Quality Score
          </div>
          <div style='font-family:DM Serif Display,serif;font-size:4rem;
                      color:{total_color};line-height:1;'>
            {total}
          </div>
          <div style='font-size:0.8rem;color:#64748b;margin-top:0.2rem;'>out of 100</div>
          <div style='background:#1e293b;border-radius:999px;height:10px;
                      margin:1rem auto;max-width:300px;overflow:hidden;'>
            <div style='background:{total_color};width:{total}%;height:100%;
                        border-radius:999px;transition:width 0.5s;'></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    for col, domain, name in zip(cols, [da, db, dc], domain_names):
        score   = domain.get("score", 0)
        weight  = domain.get("weight", 0)
        comment = domain.get("comment", "—")
        color   = _score_color(score)
        with col:
            st.markdown(
                f"""
                <div class='card' style='text-align:center;'>
                  <div class='card-title' style='justify-content:center;'>{name}</div>
                  <div style='font-size:2.4rem;font-family:DM Serif Display,serif;
                              color:{color};line-height:1;margin:0.3rem 0;'>{score}</div>
                  <div style='font-size:0.7rem;color:#64748b;margin-bottom:0.6rem;'>
                    weight {int(weight*100)}%
                  </div>
                  <div style='background:#1e293b;border-radius:999px;height:6px;
                              margin:0 auto 0.8rem auto;max-width:120px;overflow:hidden;'>
                    <div style='background:{color};width:{score}%;height:100%;border-radius:999px;'></div>
                  </div>
                  <div style='font-size:0.8rem;color:#94a3b8;line-height:1.5;text-align:left;'>
                    {comment}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class='card'>
          <div class='card-title'> STRENGTHS</div>
          <div style='font-size:0.88rem;line-height:1.7;color:#e2e8f0;'>
            {summ.get('strengths', '—')}
          </div>
        </div>
        <div class='card'>
          <div class='card-title'> AREAS FOR IMPROVEMENT</div>
          <div style='font-size:0.88rem;line-height:1.7;color:#e2e8f0;'>
            {summ.get('areasForImprovement', '—')}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander(" View Raw FQS JSON"):
        st.markdown(
            f"<div class='json-block'>{json.dumps(fqs_data, indent=2)}</div>",
            unsafe_allow_html=True,
        )
        st.download_button(
            label="Download FQS JSON",
            data=json.dumps(fqs_data, indent=2),
            file_name="fqs_score.json",
            mime="application/json",
        )
