# 🎬 AI YouTube Assistant — Timestamped Video Intelligence & Q&A

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Hybrid_RAG-BM25_%2B_TF--IDF-38BDF8?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Gemini_&_OpenAI-4285F4?style=for-the-badge&logo=google&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-brightgreen?style=for-the-badge"/>
</p>

<p align="center">
  <strong>AI YouTube Assistant</strong> turns any YouTube video or pasted transcript into an interactive, timestamp-cited Q&amp;A workspace. Built with <strong>Python</strong>, <strong>Streamlit</strong>, and a <strong>Hybrid BM25 + TF-IDF Reciprocal Rank Fusion</strong> retriever, it lets you summarize videos, jump directly to cited <code>[MM:SS]</code> moments, and chat completely offline or via Google Gemini, OpenAI, or HuggingFace.
</p>

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[YouTube URL / Pasted Transcript / Sample] --> B[Video ID & oEmbed Metadata]
    A --> C[Caption Extractor: transcript-api / timedtext XML]
    C --> D[Timestamp-Aware Chunker]
    D --> E[Hybrid Retriever: BM25 + TF-IDF + RRF]
    E --> F{AI Backend}
    F --> G[Local Offline Synthesis]
    F --> H[Gemini / OpenAI / HuggingFace]
    G --> I[Grounded Answer + Clickable MM:SS Links]
    H --> I
```

---

## ✨ Key Features

- **Resilient Transcript & Metadata Extraction:** Supports `youtube.com/watch`, `youtu.be`, `shorts`, and `embed` URLs using `youtube-transcript-api` with a built-in YouTube oEmbed + timedtext XML fallback (zero broken `pytube` dependency!).
- **Clickable `[MM:SS]` Timestamp Citations:** Every retrieved segment preserves its `start_sec` and `end_sec`, generating direct `https://youtu.be/<id>?t=<sec>` jump links inside answers, source expanders, and the transcript browser.
- **Offline-First + Flexible AI Providers:**
  - **Local Smart Extractive Mode (Default):** Synthesizes grounded answers and timeline summaries offline with zero API keys.
  - **Google Gemini (`google-genai`), OpenAI / Ollama (`openai`), & HuggingFace Inference API:** Optional cloud/local LLM backends with automatic safe offline fallback.
- **Paste Transcript & Sample Lecture Mode:** Paste plain text, `[MM:SS]` notes, or `.srt`/`.vtt` captions when a video lacks subtitles—or click **Load Sample** to try immediately.
- **Multi-Turn Video Chat & Timeline Summarizer:** Full `st.chat_message` conversation memory, auto-suggested starter questions, one-click executive timeline summaries, and searchable transcript inspection.

---

## 📁 Project Structure

```text
AI-YouTube-Assistant/
├── .streamlit/config.toml              # Dark theme configuration
├── src/
│   ├── __init__.py
│   ├── youtube_loader.py               # URL parser, oEmbed metadata, XML/SRT/VTT caption loader
│   ├── video_rag.py                    # Timestamp-preserving chunker & Hybrid BM25+TF-IDF RRF retriever
│   └── assistant_engine.py             # Local, Gemini, OpenAI, HF inference & summarizer
├── tests/
│   └── test_youtube_assistant.py       # Unit, mock-LLM & Streamlit AppTest suite
├── main_streamlit.py                   # Interactive Streamlit workspace
├── embedding_generator.py              # Backward-compatible Python API facade
├── example.env                         # Optional API token template
├── requirements.txt
├── LICENSE                             # MIT License
└── README.md
```

---

## 💻 Getting Started (Developers)

### Prerequisites

- **Python** `>= 3.11`

### Step 1 — Clone the Repository

```bash
git clone https://github.com/adityasingh300/AI-YouTube-Assistant.git
cd AI-YouTube-Assistant
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

*(Optional)* Copy `example.env` to `.env` if you want to configure `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `HUGGINGFACEHUB_API_TOKEN`.

### Step 3 — Run Tests

```bash
pytest -v
```

### Step 4 — Launch the App

```bash
streamlit run main_streamlit.py
```

Open `http://localhost:8501` in your browser. Click **Load Sample** in the sidebar to test immediately or paste any YouTube video URL.

---

## 👨‍💻 Author

**Aditya Kumar**  
*Full-Stack & AI Software Developer — Building scalable web applications, cross-platform mobile apps, real-time systems, and applied AI / RAG tools.*

- **Core Stack:** Python, PyTorch, scikit-learn, Streamlit, TypeScript / JavaScript, Next.js, Flutter & Dart, Laravel / PHP, SQLite / MySQL, and Applied RAG Systems
- **Notable Projects:**
  - **AI YouTube Assistant** — Timestamped video intelligence & Hybrid RAG Q&A studio
  - **AI Research Assistant** — Multi-agent (Research, Summarizer, Critic, Editor) RAG platform
  - **DocChatAI** — Multi-format Hybrid RAG document intelligence workspace
  - **ElectroRec AI** — Rank-based, User-CF, SVD & Hybrid recommender workbench
  - **ShopSense AI** — Multi-modal & hybrid e-commerce recommender with Starlette UI
  - **Chatter** — Real-time multi-channel WebSocket & SQLite chat platform
  - **FormCraft AI** — Full-stack AI-powered form builder with Laravel, React & Gemini
  - **MailFlow** — Cross-platform automated email scheduler in Flutter
- 💼 **LinkedIn:** [linkedin.com/in/aditya-kumar6](https://www.linkedin.com/in/aditya-kumar6/)
- 🐙 **GitHub:** [@adityasingh300](https://github.com/adityasingh300)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<p align="center">Made with ❤️ by Aditya Kumar</p>
