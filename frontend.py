from pathlib import Path
import subprocess
import sys

from streamlit import runtime


if __name__ == "__main__" and not runtime.exists():
    app_path = str(Path(__file__).resolve())
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=False)
    except FileNotFoundError:
        print("Streamlit is not installed in this environment. Run: streamlit run frontend.py")
    raise SystemExit(0)

import streamlit as st
from PIL import Image
import torch

from vqa_backend import VQABackend


st.set_page_config(page_title="VQA Assistant", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-attachment: fixed;
    }

    [data-testid="stFileUploader"] {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 10px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    header[data-testid="stHeader"] {
        background-color: rgba(0, 0, 0, 0);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_vqa_system():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return VQABackend("khaleds_model.pt", device)


backend = load_vqa_system()


with st.sidebar:
    st.title("📸 VQA Controls")
    uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])
    st.divider()
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5)
    st.info("Upload an image to start asking questions about it!")


st.title("💬 Visual QA Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

if backend is None:
    st.error("Model failed to load. Check the terminal for the exact error.")
    st.stop()

if uploaded_file:
    col1, col2 = st.columns([1, 1])

    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Current Input Image", width="stretch")

    with col2:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("What's inside this image?"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing image..."):
                    response = backend.answer_question(image, prompt, image_name=uploaded_file.name)
                    st.markdown(response)

            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()
else:
    st.warning("Please upload an image in the sidebar to begin.")












import streamlit as st
from PIL import Image
from vqa_backend import VQABackend
import torch

# --- 1. THEME & UI ---
st.set_page_config(page_title="VQA Assistant", layout="wide")

st.markdown("""
    <style>
    .stApp { background-attachment: fixed; }
    [data-testid="stFileUploader"] { background-color: rgba(255, 255, 255, 0.05); border-radius: 10px; padding: 10px; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(255, 255, 255, 0.1); }
    header[data-testid="stHeader"] { background-color: rgba(0,0,0,0); }
    </style>
    """, unsafe_allow_html=True)

# --- 2. MODEL CACHING ---
@st.cache_resource
def load_vqa_system():
    # Use GPU if available, otherwise CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        # ENSURE THIS NAME MATCHES YOUR .PT FILE
        return VQABackend("khaleds_model.pt", device)
    except Exception as e:
        st.error(f"Failed to load model. This is usually due to RAM limits. Error: {e}")
        return None

backend = load_vqa_system()

def get_nlp_embedding(text):
    """
    Placeholder: You must replace this with your actual NLP vector logic.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.randn(1, 768).to(device)

