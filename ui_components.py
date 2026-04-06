import streamlit as st
from config import FINDINGS_LABELS

def setup_ui():
    """Injects custom CSS for a modern, clinical UI."""
    st.markdown(
        """
        <style>
        /* Base typography & colors */
        @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Mono&family=Inter:wght@400;500;600&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        /* Card styling used in FQS and main UI */
        .card {
            background-color: #1e293b;
            padding: 1.5rem;
            border-radius: 0.75rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            border: 1px solid #334155;
        }
        .card-title {
            font-size: 0.9rem;
            font-weight: 600;
            letter-spacing: 1px;
            color: #94a3b8;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            text-transform: uppercase;
        }
        
        /* Layout dividers */
        .divider {
            border: 0;
            height: 1px;
            background: #334155;
            margin: 2rem 0;
        }
        
        /* JSON block styling */
        .json-block {
            background: #0f172a;
            color: #38bdf8;
            padding: 1rem;
            border-radius: 0.5rem;
            font-family: 'DM Mono', monospace;
            font-size: 0.85rem;
            white-space: pre-wrap;
            border: 1px solid #1e293b;
        }
        
        /* Emphasized clinical text */
        .clinical-value {
            color: #f8fafc;
            font-weight: 500;
            margin-bottom: 0.5rem;
        }
        .clinical-label {
            color: #94a3b8;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_parsed_report(parsed_data):
    """Renders the standard JSON schema output into a readable clinical layout."""
    if not parsed_data or "report" not in parsed_data:
        st.error("Invalid or empty report data.")
        return

    report = parsed_data["report"]

    st.markdown("### 📋 Structured Report Breakdown")

    # Top-level sections
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='clinical-label'>Technique</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='clinical-value'>{report.get('technique', '—')}</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='clinical-label'>Comparison</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='clinical-value'>{report.get('comparison', '—')}</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.markdown("<div class='clinical-label' style='color:#38bdf8;'>Impression & Recommendations</div>", unsafe_allow_html=True)
    st.info(report.get("impression", "—"))

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    st.markdown("#### Detailed Findings")
    findings = report.get("findings", {})
    
    # Filter out empty or N/A values to keep the UI clean
    ignore_vals = {"not mentioned.", "not applicable.", "not assessed on this examination.", "n/a", "—", "not assessed on this ct examination."}
    
    active_findings = {k: v for k, v in findings.items() if isinstance(v, str) and v.strip().lower() not in ignore_vals}
    
    if not active_findings:
        st.warning("No specific findings extracted.")
    else:
        for k, v in active_findings.items():
            display_name = FINDINGS_LABELS.get(k, k)
            st.markdown(f"**{display_name}:** {v}")

    with st.expander("View Raw JSON Output"):
        import json
        st.markdown(f"<div class='json-block'>{json.dumps(parsed_data, indent=2)}</div>", unsafe_allow_html=True)