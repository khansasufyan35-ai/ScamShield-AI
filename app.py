
import streamlit as st
from pathlib import Path
import pickle
import html

from predict import ScamShieldPredictor


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ScamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent


# ==========================================
# LOAD CSS
# ==========================================

CSS_PATH = BASE_DIR / "style.css"

if CSS_PATH.exists():
    css = CSS_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
else:
    st.warning("style.css file not found!")


# ==========================================
# LOAD WEBSITE MODEL
# ==========================================

@st.cache_resource
def load_website_scanner():
    return ScamShieldPredictor()


try:
    scanner = load_website_scanner()
except Exception as error:
    scanner = None
    st.error(f"Website model loading error: {error}")


# ==========================================
# LOAD SMS MODEL
# ==========================================

@st.cache_resource
def load_sms_model():
    model_path = BASE_DIR / "models" / "sms_model.pkl"

    with open(model_path, "rb") as file:
        return pickle.load(file)


try:
    sms_model = load_sms_model()
except Exception as error:
    sms_model = None
    st.error(f"SMS model loading error: {error}")


# ==========================================
# HERO SECTION
# ==========================================

st.html("""
<div class="hero">
    <div class="hero-icon">🛡️</div>

    <div class="hero-title">
        ScamShield <span>AI</span>
    </div>

    <div class="hero-subtitle">
        Intelligent Phishing &amp; SMS Scam Detection
    </div>

    <div class="status">
        <span class="status-dot"></span>
        AI SECURITY SYSTEM ONLINE
    </div>
</div>
""")


# ==========================================
# FEATURE CARDS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.html("""
    <div class="metric-card">
        <div class="metric-icon">🤖</div>
        <div class="metric-value">AI</div>
        <div class="metric-label">Detection Engine</div>
    </div>
    """)

with col2:
    st.html("""
    <div class="metric-card">
        <div class="metric-icon">🌐</div>
        <div class="metric-value">Website</div>
        <div class="metric-label">Phishing Detection</div>
    </div>
    """)

with col3:
    st.html("""
    <div class="metric-card">
        <div class="metric-icon">📩</div>
        <div class="metric-value">SMS</div>
        <div class="metric-label">Spam Detection</div>
    </div>
    """)


# ==========================================
# WEBSITE SCANNER
# ==========================================

st.html("""
<div class="section-heading">
    <div class="section-tag">WEBSITE SECURITY</div>
    <h2>Analyze a Website</h2>
    <p>Enter a website URL to check its phishing risk.</p>
</div>
""")

with st.container(border=True):

    st.html('<div class="input-label">WEBSITE URL</div>')

    with st.form("website_scanner_form"):

        website_url = st.text_input(
            "Website URL",
            placeholder="https://example.com",
            label_visibility="collapsed"
        )

        website_submitted = st.form_submit_button(
            "🔎 Scan Website",
            use_container_width=True
        )

    if website_submitted:

        if not website_url.strip():
            st.warning("Please enter a website URL.")

        elif scanner is None:
            st.error("Website model could not be loaded.")

        else:
            url = website_url.strip()

            if not url.startswith(("http://", "https://")):
                url = "https://" + url

            try:
                with st.spinner("Analyzing website security..."):
                    result = scanner.predict_website(url)

                result_text = str(result)
                result_lower = result_text.lower()

                st.html(
                    '<div class="result-heading">'
                    'Website Analysis Result</div>'
                )

                if any(word in result_lower for word in
                       ["phishing", "malicious", "suspicious"]):

                    st.error(
                        "⚠️ POTENTIAL PHISHING WEBSITE\n\n"
                        "The model identified this website "
                        "as potentially unsafe."
                    )

                elif "legitimate" in result_lower:

                    st.success(
                        "✓ LEGITIMATE WEBSITE\n\n"
                        "The model classified this website "
                        "as likely legitimate."
                    )

                else:
                    st.info(f"Model result: {result_text}")

                st.markdown(
                    f"**Scanned URL:** `{html.escape(url)}`"
                )

                st.caption(
                    "AI predictions are not a guarantee of safety. "
                    "Avoid entering passwords on unfamiliar websites."
                )

            except Exception as error:
                st.error(f"Website analysis failed: {error}")


# ==========================================
# SMS SCAM DETECTION
# ==========================================

st.html("""
<div class="section-heading">
    <div class="section-tag">MESSAGE SECURITY</div>
    <h2>Analyze an SMS Message</h2>
    <p>Check whether a text message looks like spam.</p>
</div>
""")

with st.container(border=True):

    st.html('<div class="input-label">SMS MESSAGE</div>')

    with st.form("sms_scanner_form"):

        sms_message = st.text_area(
            "SMS Message",
            placeholder="Paste your SMS message here...",
            height=150,
            label_visibility="collapsed"
        )

        sms_submitted = st.form_submit_button(
            "📩 Check SMS",
            use_container_width=True
        )

    if sms_submitted:

        if not sms_message.strip():
            st.warning("Please enter an SMS message.")

        elif sms_model is None:
            st.error("SMS model could not be loaded.")

        else:
            try:
                with st.spinner("Analyzing SMS message..."):
                    prediction = sms_model.predict(
                        [sms_message.strip()]
                    )[0]

                prediction = str(prediction).strip().lower()

                st.html(
                    '<div class="result-heading">'
                    'SMS Analysis Result</div>'
                )

                if prediction == "spam":

                    st.error(
                        "⚠️ POTENTIAL SPAM MESSAGE\n\n"
                        "This message was classified "
                        "as spam by the AI model."
                    )

                elif prediction == "ham":

                    st.success(
                        "✓ NORMAL MESSAGE\n\n"
                        "This message was classified "
                        "as normal by the AI model."
                    )

                else:
                    st.info(f"Model prediction: {prediction}")

                st.caption(
                    "AI predictions may be incorrect. "
                    "Never share passwords, OTPs, or "
                    "financial information with unknown senders."
                )

            except Exception as error:
                st.error(f"SMS analysis failed: {error}")


# ==========================================
# FOOTER
# ==========================================

st.html("""
<div class="footer">
    <div class="footer-brand">
        🛡️ ScamShield AI
    </div>

    <div>
        AI-powered website and SMS scam detection
    </div>

    <div class="footer-small">
        Built for educational and cybersecurity awareness purposes.
    </div>
</div>
""")
