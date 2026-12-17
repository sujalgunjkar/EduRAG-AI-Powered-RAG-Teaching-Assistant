# EduRAG: AI-Powered RAG Teaching Assistant (Sigma Web Development Course)

## Project Overview
EduRAG is an AI-Powered RAG Teaching assistant that helps students learn from the Sigma Web Development Course (CodeWithHarry) more efficiently.
It allows users to ask questions about web development concepts and the system automatically finds which video and timestamp explains the topic.
Users can also request summaries of any video (01–18).

## 🎥 Project Demo
[Watch EduRAG Output Demo](./EduRAG_Output_Video.mp4)

## EduRAG is built using
- RAG (Retrieval Augmented Generation).
- Local Embeddings (bge-m3).
- Local LLM (LLaMA 3.2) using Ollama.
- Whisper for speech-to-text transcription.
- Streamlit chatbot UI.

## Code and Resources Used
- Python Version: 3.12.7
- Packages: streamlit, pandas, numpy, scikit-learn, joblib, requests, whisper, ffmpeg.
- LLM Model: llama3.2 (via Ollama local model).
- Embedding Model: bge-m3 (via Ollama /api/embed).
- Speech-to-Text Model: whisper-medium.

## Install streamlit and dependencies
pip install -r requirements.txt

## Install Ollama
**https://ollama.com/download**

## Pull required models
- ollama pull bge-m3
- ollama pull llama3.2

## Data Preparation
- Extracted audio from 18 Sigma Web Development course videos.
- Transcribed audio using Whisper to generate subtitles.
- Split subtitles into timestamped chunks.
- Generated vector embeddings for each chunk using bge-m3.
- Stored chunks + embeddings inside a DataFrame (embeddings.joblib).

## This enables
Efficient semantic search and accurate topic localization in videos.

## RAG Pipeline
|**Stage:**	                  |                    **Tool Used**	        |           **Purpose**                      |
|-----------------------------|-------------------------------------------|--------------------------------------------|
|Video → Audio	              |                    ffmpeg	                |           Extract clean speech             |
|Audio → Text	                |                    Whisper                |           medium	Generate subtitles       |
|Text → Chunks	              |                    Python script	        |           Break into timestamped segments  |
|Text → Embeddings	          |                    Ollama + bge-m3	      |           Convert chunks into vectors      |
|Retrieval	                  |                    Cosine Similarity	    |           Find relevant chunk for a query  |
|Response Generation	        |                    llama3.2	              |           Answer based on retrieved chunk  |

## Example User Queries
|**Query**	                      |                 **What EduRAG does**                                                    |
|---------------------------------|-----------------------------------------------------------------------------------------|
|Where are forms taught?          |              Searches embeddings → finds exact video + timestamp → returns link         |
|Give summary of video 07 	      |              Summarizes using LLaMA and adds learning link                              |
|Explain flexbox  	              |              Retrieves relevant explanation from whichever video contains it            |

## Running the Application
- Start Ollama server first: ollama serve
- Run Streamlit UI: streamlit run app.py

## Model Performance
- The system retrieves the correct video segment with high semantic similarity because embeddings capture meaning rather than exact keywords.
- The LLaMA model then explains the concept in simple, structured language suitable for learners.

## Future Improvements
- Add support for full playlist indexing and scaling.
- Add quiz and testing mode.
- Deploy model on a GPU cloud instance for public access.
