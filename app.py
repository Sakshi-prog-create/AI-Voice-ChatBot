
import os
import io
import streamlit as st
from groq import Groq
from dotenv import load_dotenv
from streamlit_mic_recorder import mic_recorder
from gtts import gTTS

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Voice AI Assistant",
    page_icon="🎙️",
    layout="centered"
)

# Background design
st.markdown("""

<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #f0f4ff 0%,
        #e0f2fe 50%,
        #ede9fe 100%
    );
    color: #1e293b;
}

/* Keep content areas transparent */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background: transparent !important;
}

/* Header */
h1 {
    color: #312e81 !important;
    text-align: center;
    font-size: 44px !important;
    font-weight: 800;
}

h2, h3 {
    color: #3730a3 !important;
}

/* Normal text */
p, label {
    color: #334155;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #4f46e5;
    color: white !important;
}

/* Text areas */
.stTextArea textarea {
    background: white !important;
    color: #1e293b !important;
    border: 1px solid #c7d2fe;
    border-radius: 12px;
}

/* Hide decorative header background */
[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)
)

st.divider()

# API connection
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Please add your Groq API key in the .env file.")
    st.stop()

client = Groq(api_key=api_key)

# Microphone in center

# Microphone section
st.markdown(
    "<h3 style='text-align:center;'>Speak Your Question</h3>",
    unsafe_allow_html=True

)



col1, col2, col3 = st.columns([1, 2, 1])
audio = mic_recorder(
            start_prompt="🎤Ask Anything",
            stop_prompt="⏹️ Stop",
            key="voice_recorder"
        )

# Store question and answer
if "question" not in st.session_state:
    st.session_state.question = ""

if "answer" not in st.session_state:
    st.session_state.answer = ""

# Speech to text
if audio and audio.get("bytes"):

    if st.session_state.get("audio_id") != audio.get("id"):

        st.session_state.audio_id = audio.get("id")
        st.session_state.question = ""
        st.session_state.answer = ""

        try:
            with st.spinner("Converting speech into text..."):

                transcription = client.audio.transcriptions.create(
                    file=("recording.wav", audio["bytes"]),
                    model="whisper-large-v3",
                    response_format="text",
                    temperature=0
                )

                st.session_state.question = str(transcription).strip()

        except Exception as e:
            st.error(f"Transcription error: {e}")

# Show converted text
if st.session_state.question:

    st.subheader("Your Converted Text")

    st.text_area(
        "Speech to Text",
        value=st.session_state.question,
        height=120,
        disabled=True
    )

    # Generate AI answer
    if st.button("Get AI Answer"):

        try:
            with st.spinner("AI is thinking..."):

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful voice AI assistant. "
                                "Answer clearly in simple English."
                            )
                        },
                        {
                            "role": "user",
                            "content": st.session_state.question
                        }
                    ],
                    max_completion_tokens=300
                )

                st.session_state.answer = (
                    response.choices[0].message.content
                )

        except Exception as e:
            st.error(f"AI error: {e}")

# Show AI answer and voice
if st.session_state.answer:

    st.subheader("AI Answer")

    st.success(st.session_state.answer)

    try:
        with st.spinner("Generating voice response..."):

            tts = gTTS(
                text=st.session_state.answer,
                lang="en"
            )

            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)

        st.subheader("Listen to AI Answer")

        st.audio(
            audio_buffer.getvalue(),
            format="audio/mp3"
        )



    except Exception as e:
        st.error(f"Voice generation error: {e}")

st.divider()

