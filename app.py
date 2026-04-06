import streamlit as st
import json
import time

from config import GGUF_REPO, BIOGPT_MODELS,HF_TOKEN, GEMINI_API_KEY
from ui_components import setup_ui, render_parsed_report
from models import list_gguf_files, load_gguf_model, load_medgemma_model, load_biogpt_model
from inference import generate_report_gguf, generate_report_medgemma, generate_report_biogpt, generate_report_gemini_stream
from fqs import build_fqs_prompt, score_report_gguf, score_report_medgemma, score_report_gemini, render_fqs_result

# ─── PAGE CONFIG & UI SETUP ──────────────────────────────────────────────────
st.set_page_config(page_title="MGH Abdominal AI", layout="wide", page_icon="🏥")
setup_ui()

# ─── SESSION STATE INITIALIZATION ────────────────────────────────────────────
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "llm" not in st.session_state:         # For GGUF
    st.session_state.llm = None
if "model" not in st.session_state:       # For Transformers/BioGPT
    st.session_state.model = None
if "tokenizer" not in st.session_state:   # For Transformers/BioGPT
    st.session_state.tokenizer = None
if "active_model_type" not in st.session_state:
    st.session_state.active_model_type = None
if "parsed_report_cache" not in st.session_state:
    st.session_state.parsed_report_cache = None

# ─── SIDEBAR: MODEL CONFIGURATION ────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    
    engine_choice = st.radio("Inference Engine", ["Local (GGUF / Transformers)", "Gemini API"])
    
    if engine_choice == "Local (GGUF / Transformers)":
        hf_token = st.text_input("HuggingFace Token (Optional)", value=HF_TOKEN, type="password")
        model_family = st.selectbox("Model Architecture", ["GGUF (MedGemma)", "Transformers (MedGemma 4B)", "BioGPT"])
        
        if model_family == "GGUF (MedGemma)":
            if st.button("Fetch GGUF Files"):
                files = list_gguf_files(GGUF_REPO, hf_token)
                st.session_state.gguf_files = files
            
            file_list = st.session_state.get("gguf_files", [])
            selected_file = st.selectbox("Select File", file_list) if file_list else None
            n_gpu_layers = st.number_input("GPU Layers", min_value=-1, value=-1, help="-1 for all layers on GPU")
            
            if st.button("Load GGUF Model", type="primary") and selected_file:
                with st.spinner(f"Downloading & Loading {selected_file}..."):
                    llm, size, mode = load_gguf_model(GGUF_REPO, selected_file, hf_token, n_gpu_layers)
                    st.session_state.llm = llm
                    st.session_state.active_model_type = "GGUF"
                    st.session_state.model_loaded = True
                    st.success(f"Loaded: {mode}")

        elif model_family == "Transformers (MedGemma 4B)":
            if st.button("Load MedGemma-4B-IT", type="primary"):
                with st.spinner("Loading Transformers model..."):
                    model, tokenizer, mode = load_medgemma_model(hf_token)
                    st.session_state.model = model
                    st.session_state.tokenizer = tokenizer
                    st.session_state.active_model_type = "MedGemma"
                    st.session_state.model_loaded = True
                    st.success(f"Loaded: {mode}")

        elif model_family == "BioGPT":
            bg_model_name = st.selectbox("Select BioGPT Model", list(BIOGPT_MODELS.keys()))
            if st.button("Load BioGPT", type="primary"):
                with st.spinner(f"Loading {bg_model_name}..."):
                    model, tokenizer, mode = load_biogpt_model(BIOGPT_MODELS[bg_model_name])
                    st.session_state.model = model
                    st.session_state.tokenizer = tokenizer
                    st.session_state.active_model_type = "BioGPT"
                    st.session_state.model_loaded = True
                    st.success(f"Loaded: {mode}")
                    
    else:
        gemini_api_key = st.text_input("Google Gemini API Key", value=GEMINI_API_KEY, type="password")
        gemini_model = st.selectbox("Gemini Model", ["gemini-1.5-pro-latest", "gemini-1.5-flash-latest", "gemini-2.0-flash"])
        if st.button("Set Gemini Active", type="primary"):
            if gemini_api_key:
                st.session_state.active_model_type = "Gemini"
                st.session_state.gemini_key = gemini_api_key
                st.session_state.gemini_model = gemini_model
                st.session_state.model_loaded = True
                st.success("Gemini API Configured")
            else:
                st.error("Please provide an API Key.")

    if st.session_state.model_loaded:
        st.info(f"🟢 Active Engine: **{st.session_state.active_model_type}**")

# ─── MAIN APP AREA ───────────────────────────────────────────────────────────
st.title("🏥 MGH Abdominal Imaging AI")
st.markdown("Automated structuring and quality assessment of abdominal radiology reports.")

raw_report = st.text_area("Input Raw Radiology Report", height=250, placeholder="Paste free-text report here...")

# ─── INFERENCE (STRUCTURING) ───
if st.button("Parse & Structure Report", type="primary", use_container_width=True):
    if not st.session_state.model_loaded:
        st.error("Please load a model or configure Gemini from the sidebar first.")
    elif not raw_report.strip():
        st.warning("Please paste a report to parse.")
    else:
        st.session_state.parsed_report_cache = None # reset cache
        active = st.session_state.active_model_type
        
        with st.spinner("Processing..."):
            if active == "GGUF":
                result, raw_out, speed = generate_report_gguf(st.session_state.llm, raw_report)
                st.caption(f"Speed: {speed}")
            elif active == "MedGemma":
                result, raw_out, speed = generate_report_medgemma(st.session_state.model, st.session_state.tokenizer, raw_report)
                st.caption(f"Speed: {speed}")
            elif active == "BioGPT":
                result, raw_out, speed = generate_report_biogpt(st.session_state.model, st.session_state.tokenizer, raw_report)
                st.caption(f"Speed: {speed}")
            elif active == "Gemini":
                result = None
                placeholder = st.empty()
                stream = generate_report_gemini_stream(st.session_state.gemini_key, st.session_state.gemini_model, raw_report)
                for chunk in stream:
                    if chunk["type"] == "chunk":
                        # Optional: live update placeholder here if desired
                        pass
                    elif chunk["type"] == "done":
                        result = chunk["result"]
                        raw_out = chunk["raw"]
            
            if result:
                st.session_state.parsed_report_cache = result
                st.success("Successfully parsed report structure.")
            else:
                st.error("Model failed to output valid JSON. See raw output.")
                with st.expander("Raw Output"):
                    st.text(raw_out)

if st.session_state.parsed_report_cache:
    render_parsed_report(st.session_state.parsed_report_cache)

# ─── FOUNDATIONAL QUALITY SCORE (FQS) ───
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.subheader("📊 Foundational Quality Score (FQS)")

with st.expander("Configure FQS Parameters", expanded=False):
    c1, c2 = st.columns(2)
    clin_scenario = c1.text_input("Clinical Scenario", value="Routine follow-up.")
    clin_question = c2.text_input("Clinical Question", value="Evaluate for interval change.")
    
    st.markdown("**Domains & Weights (Must sum to 1.0)**")
    d1, d2, d3 = st.columns(3)
    domA_name = d1.text_input("Domain A", value="Accuracy & Completeness")
    domA_wt   = d1.number_input("Weight A", value=0.5, step=0.1)
    domB_name = d2.text_input("Domain B", value="Clarity & Conciseness")
    domB_wt   = d2.number_input("Weight B", value=0.3, step=0.1)
    domC_name = d3.text_input("Domain C", value="Actionable Recommendations")
    domC_wt   = d3.number_input("Weight C", value=0.2, step=0.1)

if st.button("Evaluate Quality (FQS)", use_container_width=True):
    if not st.session_state.model_loaded:
        st.error("Please configure an engine first.")
    elif round(domA_wt + domB_wt + domC_wt, 2) != 1.0:
        st.error(f"Weights must sum to 1.0 (Currently: {domA_wt + domB_wt + domC_wt})")
    elif not raw_report.strip():
        st.warning("Please provide a report in the text area above.")
    else:
        prompt = build_fqs_prompt(
            clin_scenario, clin_question, raw_report,
            domA_name, domA_wt, domB_name, domB_wt, domC_name, domC_wt
        )
        active = st.session_state.active_model_type
        
        if active == "BioGPT":
            st.error("BioGPT is a completion model and does not support instruction-based FQS evaluation.")
        else:
            with st.spinner(f"Calculating FQS using {active}..."):
                if active == "GGUF":
                    parsed, err, speed = score_report_gguf(st.session_state.llm, prompt)
                elif active == "MedGemma":
                    parsed, err, speed = score_report_medgemma(st.session_state.model, st.session_state.tokenizer, prompt)
                elif active == "Gemini":
                    parsed, err = score_report_gemini(st.session_state.gemini_key, st.session_state.gemini_model, prompt)
                
                if parsed:
                    st.balloons()
                    render_fqs_result(parsed, [domA_name, domB_name, domC_name])
                else:
                    st.error("Failed to generate FQS JSON.")
                    with st.expander("Raw Error/Output"):
                        st.text(err)