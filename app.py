import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import time

# ------------------- PAGE SETUP -------------------
st.set_page_config(page_title="EduRAG - AI Video Tutor", page_icon="🎓", layout="centered")

# ------------------- CSS -------------------
st.markdown("""
<style>
body {background-color: #0d1117; color: white;}
.main {background-color: #0d1117;}
.chat-message {padding: 12px 16px; border-radius: 10px; margin-bottom: 12px; max-width: 85%; word-wrap: break-word; line-height: 1.6;}
.user-msg {background-color: #1f6feb; color: white; align-self: flex-end; margin-left: auto;}
.bot-msg {background-color: #21262d; color: #e6edf3; border: 1px solid #30363d;}
.chat-container {display: flex; flex-direction: column;}
.header {text-align: center; padding: 20px; font-size: 1.7em; font-weight: 700; color: #58a6ff; border-bottom: 1px solid #30363d; margin-bottom: 10px;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ------------------- HEADER -------------------
st.markdown("<div class='header'>🎓 Welcome to EduRAG</div>", unsafe_allow_html=True)

# ------------------- FUNCTIONS -------------------
def format_timestamp(seconds):
    """Convert seconds → MM:SS format"""
    minutes = int(seconds // 60)
    sec = int(seconds % 60)
    return f"{minutes:02d}:{sec:02d}"

def create_embedding(text_list):
    """Generate embeddings using Ollama locally."""
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })
    return r.json()["embeddings"]

def inference(prompt):
    """Generate response using Llama or your chosen Ollama model."""
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    return r.json()["response"]

# ------------------- LOAD EMBEDDINGS -------------------
df = joblib.load('embeddings.joblib')

# ------------------- YOUTUBE LINKS -------------------
video_links = {
    "01": "https://www.youtube.com/watch?v=tVzUXW6siu0&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w",
    "02": "https://www.youtube.com/watch?v=kJEsTjH5mVg&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=2",
    "03": "https://www.youtube.com/watch?v=BGeDBfCIqas&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=3",
    "04": "https://www.youtube.com/watch?v=nXba2-mgn1k&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=4",
    "05": "https://www.youtube.com/watch?v=1BsVhumGlNc&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=5",
    "06": "https://www.youtube.com/watch?v=CyRlWlaJnTY&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=6",
    "07": "https://www.youtube.com/watch?v=tLBlhp0SA_0&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=7",
    "08": "https://www.youtube.com/watch?v=vnnlUCLfn6I&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=8",
    "09": "https://www.youtube.com/watch?v=vlAWzsGd-Yk&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=9",
    "10": "https://www.youtube.com/watch?v=XZwBNDGuWGU&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=10",
    "11": "https://www.youtube.com/watch?v=fhoDRB53DwY&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=11",
    "12": "https://www.youtube.com/watch?v=5xFRg_TzlAg&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=12",
    "13": "https://www.youtube.com/watch?v=cvsbHZcDx8w&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=13",
    "14": "https://www.youtube.com/watch?v=1dkfuga2_Ps&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=14",
    "15": "https://www.youtube.com/watch?v=-XwZpYIyCEA&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=15",
    "16": "https://www.youtube.com/watch?v=anGMeDGvZhw&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=16",
    "17": "https://www.youtube.com/watch?v=1cEG1T8beO4&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=17",
    "18": "https://www.youtube.com/watch?v=Xrxd6cEajhM&list=PLu0W_9lII9agq5TrH9XLIKQvv0iaF2X3w&index=18"
}

# ------------------- SESSION STATE -------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! 👋 I'm EduRAG — your AI video assistant. Ask me where a topic is taught in Sigma Web Development Course of CodeWithHarry and also get a summary of any video (01-18)!"}
    ]

# ------------------- DISPLAY CHAT -------------------
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"<div class='chat-message user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-message bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)

# ------------------- USER INPUT -------------------
user_input = st.chat_input("Type your question here...")

# ------------------- MAIN LOGIC -------------------
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.markdown(f"<div class='chat-message user-msg'>{user_input}</div>", unsafe_allow_html=True)

    with st.spinner("EduRAG is analyzing your question..."):
        # ----------------- SUMMARY REQUEST -----------------
        if "summary" in user_input.lower():
            video_number = None
            for num in video_links.keys():
                if num in user_input:
                    video_number = num
                    break

            if video_number:
                video_df = df[df['number'] == int(video_number)].copy()
                video_df["start"] = video_df["start"].apply(format_timestamp)
                video_df["end"] = video_df["end"].apply(format_timestamp)

                prompt = f"""
You are EduRAG, an intelligent teaching assistant. 
Below are subtitle chunks of video {video_number} from Sigma Web Development Course:

{video_df[["title", "number", "start", "end", "text"]].to_json(orient="records", indent=2)}

🎯 Your task:
- Provide a **meaningful and concise summary** of what is taught in this video.
- Include the YouTube link directly: {video_links[video_number]}
- End by politely suggesting the learner refer to the video for detailed understanding.
- Add a motivational learning quote at the end, starting with 'Quote:'
- Use a friendly and professional tone.
"""
                response = inference(prompt)
            else:
                response = "Please specify the video number (01-18) for which you want the summary."

        # ----------------- TOPIC SEARCH -----------------
        else:
            question_embedding = create_embedding([user_input])[0]
            similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
            top_results = 5
            max_indx = similarities.argsort()[::-1][0:top_results]
            new_df = df.loc[max_indx].copy()
            new_df["start"] = new_df["start"].apply(format_timestamp)
            new_df["end"] = new_df["end"].apply(format_timestamp)

            # Determine the video number from top match
            video_num = str(new_df.iloc[0]['number']).zfill(2)

            prompt = f"""
You are EduRAG, an intelligent teaching assistant for the Sigma Web Development Course.

Below are subtitle chunks with:
- title
- video number
- start and end time (in MM:SS format)
- spoken text

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records", indent=2)}

-------------------------------------------------
User asked: "{user_input}"

🎯 Your task:
- Clearly tell **in which video** the topic is covered.
- Mention **exact timestamps** like “from 02:15 to 04:30”.
- Explain briefly what is taught there.
- Include the YouTube link directly: {video_links[video_num]}
- End by politely suggesting the learner refer to the video for detailed understanding.
- Add a motivational learning quote at the end, starting with 'Quote:'
- Use a friendly and professional tone.
"""
            response = inference(prompt)

        # ----------------- DISPLAY RESPONSE -----------------
        time.sleep(1.5)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.markdown(f"<div class='chat-message bot-msg'>{response}</div>", unsafe_allow_html=True)
