import sys, time
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="Public Service Assistant",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #111111; color: #f0f0f0; }
    .main .block-container { background-color: #111111; padding-top: 2rem; max-width: 900px; }
    [data-testid="stSidebar"] { background-color: #1c1c1c; border-right: 1px solid #2c2c2c; }
    [data-testid="stSidebar"] * { color: #cccccc !important; }
    [data-testid="stSidebar"] .stButton > button {
        background-color: #252525 !important;
        color: #cccccc !important;
        border: 1px solid #333333 !important;
        border-radius: 6px !important;
        text-align: left !important;
        font-size: 12px !important;
        padding: 6px 10px !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #2e2e2e !important;
        border-color: #555555 !important;
    }
    [data-testid="stChatMessage"] {
        background-color: #1c1c1c !important;
        border: 1px solid #2c2c2c !important;
        border-radius: 8px !important;
        padding: 16px 20px !important;
        margin-bottom: 10px !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background-color: #181e26 !important;
        border-color: #243040 !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span { color: #eeeeee !important; }
    [data-testid="stChatMessage"] h2 { color: #90b8e0 !important; font-size: 16px !important; margin-top: 14px !important; border-bottom: 1px solid #2c2c2c; padding-bottom: 4px; }
    [data-testid="stChatMessage"] h3 { color: #aaccee !important; font-size: 14px !important; margin-top: 10px !important; }
    [data-testid="stChatMessage"] strong { color: #d0e8ff !important; }
    [data-testid="stChatMessage"] a { color: #6aadff !important; }
    [data-testid="stChatInput"] textarea {
        background-color: #1c1c1c !important;
        color: #f0f0f0 !important;
        border: 1px solid #333333 !important;
        border-radius: 8px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: #555555 !important; }
    h1 { color: #f0f0f0 !important; font-size: 22px !important; font-weight: 600 !important; }
    h2, h3 { color: #cccccc !important; }
    p, li, label, span { color: #cccccc !important; }
    hr { border-color: #2c2c2c !important; }
    .stAlert { background-color: #1c2636 !important; border: 1px solid #2a3f5f !important; border-radius: 8px !important; color: #cccccc !important; }
    .stCaptionContainer { color: #666666 !important; }
    [data-testid="stExpander"] { background-color: #1c1c1c !important; border: 1px solid #2c2c2c !important; border-radius: 6px !important; }
    [data-testid="stCheckbox"] label { color: #cccccc !important; }
    [data-testid="chatAvatarIcon-user"],
    [data-testid="chatAvatarIcon-assistant"] { display: none !important; }
    ::-webkit-scrollbar { width: 5px; }
    ::-webkit-scrollbar-track { background: #111111; }
    ::-webkit-scrollbar-thumb { background: #333333; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models, please wait...")
def load_pipeline():
    from src.pipeline import PublicServicePipeline
    return PublicServicePipeline.get()

@st.cache_resource(show_spinner="Loading Whisper model...")
def load_whisper():
    import whisper
    return whisper.load_model("small")


with st.sidebar:
    st.markdown("### Public Service Assistant")
    st.markdown("Find government schemes and file grievances.")
    st.divider()

    st.markdown("**Example queries**")
    examples = [
        "35 year old SC farmer from Bihar, rural area. What schemes can I get?",
        "Widow with 2 children, income below 1 lakh. Need financial help.",
        "PM-Kisan payment not received for 3 months. How to complain?",
        "OBC student looking for higher education scholarship.",
        "Unemployed youth from Rajasthan looking for skill development.",
        "Disabled person from Maharashtra. What benefits am I eligible for?",
    ]
    for ex in examples:
        if st.button(ex[:55] + "...", use_container_width=True, key=ex):
            st.session_state["prefill"] = ex

    st.divider()
    show_debug = st.checkbox("Show debug info", value=False)

    st.divider()
    st.markdown("**Stack**")
    st.markdown("Intent: DistilBERT")
    st.markdown("Retrieval: Sentence-BERT + FAISS")
    st.markdown("Generation: gemma2:2b via Ollama")
    st.markdown("Voice: Whisper (small)")
    st.markdown("Corpus: 4,000+ government schemes")


st.markdown("# Public Service AI Assistant")
st.markdown("Describe your situation in plain language to find relevant government schemes or get help filing a complaint.")
st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Default response lang is English (overridden by voice detection)
if "response_lang" not in st.session_state:
    st.session_state["response_lang"] = "en"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_debug and "meta" in msg:
            meta = msg["meta"]
            st.caption(
                f"Intent: {meta.get('intent','').upper()}  |  "
                f"Confidence: {meta.get('conf', 0):.0%}  |  "
                f"Profile: {meta.get('profile', {})}  |  "
                f"Lang: {meta.get('lang', 'en')}"
            )

# ── Input ─────────────────────────────────────────────────
prefill    = st.session_state.pop("prefill", "")
user_input = st.chat_input("Describe your situation...")
if prefill and not user_input:
    user_input = prefill

# ── Voice input ───────────────────────────────────────────
st.markdown("**Or use voice input:**")
col1, col2 = st.columns([1, 1])

with col1:
    lang_choice = st.selectbox(
        "Language",
        ["Auto-detect", "English", "Hindi", "Tamil"],
        label_visibility="collapsed"
    )

with col2:
    voice_btn = st.button("🎙️ Speak (10s)")

lang_map = {
    "Auto-detect": None,
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta"
}

if voice_btn:
    with st.spinner("Listening... speak now 🎙️"):
        try:
            from src.voice_input import record_and_transcribe
            whisper_model = load_whisper()
            transcribed, detected_lang = record_and_transcribe(
                duration=6,
                language=lang_map[lang_choice],
                model=whisper_model
            )
            if transcribed:
                st.success(f"Heard ({detected_lang.upper()}): _{transcribed}_")
                user_input = transcribed
                st.session_state["response_lang"] = detected_lang  # store for pipeline
            else:
                st.warning("Could not hear anything, try again.")
        except Exception as e:
            st.error(f"Voice error: {e}")

# ── Pipeline ──────────────────────────────────────────────
if user_input:
    # Text input resets lang to English
    if not voice_btn:
        st.session_state["response_lang"] = "en"

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            try:
                pipe    = load_pipeline()
                t0      = time.time()
                result  = pipe.run(
                    query         = user_input,
                    response_lang = st.session_state["response_lang"]
                )
                elapsed = time.time() - t0

                st.markdown(result.response)

                st.session_state.messages.append({
                    "role"    : "assistant",
                    "content" : result.response,
                    "meta"    : {
                        "intent"  : result.intent,
                        "conf"    : result.intent_conf,
                        "profile" : result.profile,
                        "lang"    : st.session_state["response_lang"],
                    },
                    "schemes" : result.top_schemes,
                })

            except FileNotFoundError as e:
                st.error(f"Setup incomplete: {e} — Run: python scripts/build_index.py")
            except Exception as e:
                st.error(f"Error: {e}")

if not st.session_state.messages:
    st.info(
        "Welcome. I can help you:\n\n"
        "- Find government schemes you are eligible for (agriculture, health, education, employment)\n"
        "- Guide you through filing grievances about public services\n\n"
        "Simply describe your situation to get started."
    )