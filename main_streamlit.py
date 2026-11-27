"""AI YouTube Assistant — Timestamped Video Intelligence & Q&A Studio."""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from src.assistant_engine import (
    ALL_PROVIDERS,
    GEMINI_MODELS,
    HF_MODELS,
    OPENAI_MODELS,
    PROVIDER_GEMINI,
    PROVIDER_HUGGINGFACE,
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    answer_video_question,
    suggest_video_questions,
    summarize_video,
)
from src.video_rag import RetrievedVideoChunk, VideoHybridRetriever, chunk_video_transcript
from src.youtube_loader import (
    VideoDocument,
    build_timestamp_url,
    format_timestamp,
    get_sample_video_document,
    load_youtube_video,
    parse_pasted_transcript,
)

st.set_page_config(
    page_title="AI YouTube Assistant | Smart Video Q&A",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at 12% 10%, rgba(239, 68, 68, 0.08), transparent 34%),
                    radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.08), transparent 34%),
                    #0B1120;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.88), rgba(15, 23, 42, 0.94));
        border: 1px solid rgba(248, 113, 113, 0.25);
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: rgba(17, 24, 39, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
    .metric-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
    }
    .metric-value {
        font-size: 1.2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.15rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "video_doc": None,
        "chunks": [],
        "retriever": None,
        "messages": [],
        "pending_prompt": None,
        "load_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _index_video(video: VideoDocument, chunk_chars: int = 650) -> None:
    chunks = chunk_video_transcript(video, max_chars=chunk_chars, overlap_segments=1)
    st.session_state.video_doc = video
    st.session_state.chunks = chunks
    st.session_state.retriever = VideoHybridRetriever(chunks)
    st.session_state.messages = []
    st.session_state.load_error = None


def _render_citations(citations: list[RetrievedVideoChunk]) -> None:
    if not citations:
        return
    with st.expander(f"Timestamped Sources ({len(citations)} segments)", expanded=False):
        for idx, item in enumerate(citations, start=1):
            c = item.chunk
            jump = f" · [Jump to Video]({c.jump_url})" if c.jump_url else ""
            st.markdown(
                f"**[{idx}] `{c.timestamp_label}`** · Relevance: `{item.score:.3f}` "
                f"*(TF-IDF: {item.tfidf_score:.2f}, BM25: {item.bm25_score:.2f})*{jump}"
            )
            st.caption(c.text)


def _run_query(
    prompt: str,
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    top_k: int,
) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    video: VideoDocument | None = st.session_state.video_doc
    retriever: VideoHybridRetriever | None = st.session_state.retriever

    if video is None or retriever is None:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Please load a YouTube video URL, paste a transcript, or click **Load Sample** first.",
                "citations": [],
                "meta": {"provider": PROVIDER_LOCAL, "model": "local-extractive-v1"},
            }
        )
        return

    retrieved = retriever.retrieve(prompt, top_k=top_k)
    res = answer_video_question(
        query=prompt,
        video=video,
        retrieved=retrieved,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        chat_history=st.session_state.messages[:-1],
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": res.answer,
            "citations": res.citations,
            "fallback_notice": res.fallback_notice,
            "meta": {"provider": res.provider_used, "model": res.model_used},
        }
    )


def main() -> None:
    _init_state()

    with st.sidebar:
        st.markdown("## 🎬 YouTube Assistant")
        st.caption("Timestamped Video RAG & Summarizer")
        st.divider()

        st.subheader("1. Load Video")
        yt_url = st.text_input(
            "YouTube URL or Video ID",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        col_load, col_sample = st.columns(2)
        load_clicked = col_load.button("Analyze Video", use_container_width=True)
        sample_clicked = col_sample.button("Load Sample", use_container_width=True)

        st.divider()
        st.subheader("2. AI Engine")
        provider = st.selectbox("Answer Provider", ALL_PROVIDERS, index=0)

        api_key = ""
        base_url = ""
        if provider == PROVIDER_LOCAL:
            model = "local-extractive-v1"
            st.info("Works 100% offline with timestamped citations.", icon="⚡")
        elif provider == PROVIDER_GEMINI:
            model = st.selectbox("Gemini Model", GEMINI_MODELS, index=0)
            api_key = st.text_input(
                "Gemini API Key",
                value=os.environ.get("GEMINI_API_KEY", ""),
                type="password",
            )
        elif provider == PROVIDER_OPENAI:
            model = st.selectbox("OpenAI / Local Model", OPENAI_MODELS, index=0)
            api_key = st.text_input(
                "API Key",
                value=os.environ.get("OPENAI_API_KEY", ""),
                type="password",
            )
            base_url = st.text_input("Base URL (optional)", value="", placeholder="http://localhost:11434/v1")
        else:
            model = st.selectbox("HuggingFace Model", HF_MODELS, index=0)
            api_key = st.text_input(
                "HF API Token",
                value=os.environ.get("HUGGINGFACEHUB_API_TOKEN", ""),
                type="password",
            )

        temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.2, 0.05)
        chunk_chars = st.slider("Chunk Window (chars)", 300, 1200, 650, 50)
        top_k = st.slider("Top-K Evidence Segments", 1, 8, 4, 1)

        st.divider()
        col_sum, col_clr = st.columns(2)
        summarize_clicked = col_sum.button(
            "Summarize",
            use_container_width=True,
            disabled=st.session_state.video_doc is None,
        )
        clear_clicked = col_clr.button(
            "Clear Chat",
            use_container_width=True,
            disabled=not st.session_state.messages,
        )

        st.divider()
        st.caption(
            "Built by **Aditya Kumar** · "
            "[GitHub](https://github.com/adityasingh300) · "
            "[LinkedIn](https://www.linkedin.com/in/aditya-kumar6/)"
        )

    if load_clicked:
        try:
            with st.spinner("Fetching video metadata & captions..."):
                doc = load_youtube_video(yt_url)
                _index_video(doc, chunk_chars=chunk_chars)
        except Exception as exc:
            st.session_state.load_error = str(exc)

    if sample_clicked:
        _index_video(get_sample_video_document(), chunk_chars=chunk_chars)

    if clear_clicked:
        st.session_state.messages = []
        st.rerun()

    if summarize_clicked and st.session_state.video_doc is not None:
        res = summarize_video(
            st.session_state.video_doc,
            st.session_state.chunks,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        st.session_state.messages.append({"role": "user", "content": "Summarize the key points of this video."})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": res.answer,
                "citations": res.citations,
                "fallback_notice": res.fallback_notice,
                "meta": {"provider": res.provider_used, "model": res.model_used},
            }
        )

    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin:0 0 0.35rem 0; color:#F8FAFC;">🎬 AI YouTube Assistant — Timestamped Video Intelligence</h2>
            <p style="margin:0; color:#94A3B8;">
                Extract transcripts, summarize lectures, jump straight to cited <code>[MM:SS]</code> timestamps,
                and chat with any video offline or via Gemini, OpenAI, or HuggingFace.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.load_error:
        st.error(st.session_state.load_error)

    video: VideoDocument | None = st.session_state.video_doc
    chunks = st.session_state.chunks

    if video is not None:
        info_col1, info_col2 = st.columns([1, 3])
        with info_col1:
            if video.thumbnail_url:
                st.image(video.thumbnail_url, use_container_width=True)
            else:
                st.info("Sample Offline Video Loaded")
        with info_col2:
            st.subheader(video.title)
            st.caption(f"Channel: **{video.author}** · [Open on YouTube]({video.url})")
            m1, m2, m3 = st.columns(3)
            m1.markdown(
                f"<div class='metric-card'><div class='metric-label'>Duration</div><div class='metric-value'>{format_timestamp(video.duration_sec)}</div></div>",
                unsafe_allow_html=True,
            )
            m2.markdown(
                f"<div class='metric-card'><div class='metric-label'>Segments</div><div class='metric-value'>{len(video.segments)}</div></div>",
                unsafe_allow_html=True,
            )
            m3.markdown(
                f"<div class='metric-card'><div class='metric-label'>Indexed Chunks</div><div class='metric-value'>{len(chunks)}</div></div>",
                unsafe_allow_html=True,
            )

    st.write("")
    tab_chat, tab_transcript, tab_paste = st.tabs(
        ["💬 Video Chat & Summary", "📜 Timestamped Transcript", "📋 Paste Transcript"]
    )

    with tab_chat:
        if video is None:
            st.info(
                "Enter a YouTube URL in the sidebar and click **Analyze Video**, "
                "or click **Load Sample** to test immediately."
            )
        else:
            suggestions = suggest_video_questions(video, max_questions=4)
            if suggestions and not st.session_state.messages:
                st.markdown("**Suggested Questions:**")
                cols = st.columns(len(suggestions))
                for idx, q in enumerate(suggestions):
                    if cols[idx].button(q, key=f"yt_sug_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = q

        for msg in st.session_state.messages:
            role = msg.get("role", "assistant")
            with st.chat_message("user" if role == "user" else "assistant"):
                if msg.get("fallback_notice"):
                    st.warning(msg["fallback_notice"])
                st.markdown(msg.get("content", ""))
                if role == "assistant" and msg.get("meta"):
                    meta = msg["meta"]
                    st.caption(f"Engine: {meta.get('provider')} · Model: `{meta.get('model')}`")
                if role == "assistant" and msg.get("citations"):
                    _render_citations(msg["citations"])

        typed = st.chat_input("Ask anything about the video...")
        active_prompt = typed or st.session_state.pop("pending_prompt", None)
        if active_prompt:
            _run_query(
                prompt=active_prompt,
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                top_k=top_k,
            )
            st.rerun()

    with tab_transcript:
        if video is None:
            st.info("Load a video or paste a transcript to explore timestamped captions.")
        else:
            filter_kw = st.text_input("Search transcript...", value="")
            shown = [
                s
                for s in video.segments
                if not filter_kw.strip() or filter_kw.lower() in s.text.lower()
            ]
            st.caption(f"Showing {len(shown)} of {len(video.segments)} segments")
            for seg in shown[:100]:
                jump = build_timestamp_url(video.video_id, seg.start_sec)
                ts_md = f"[`{seg.timestamp_label}`]({jump})" if jump else f"`{seg.timestamp_label}`"
                st.markdown(f"- {ts_md} {seg.text}")

    with tab_paste:
        st.write("Paste any plain-text, `[MM:SS]` timestamped, or `.srt` / `.vtt` transcript:")
        custom_title = st.text_input("Video Title (optional)", value="Custom Transcript Session")
        raw_transcript = st.text_area(
            "Transcript Text",
            height=220,
            placeholder="[00:00] Welcome to today's session...\n[00:15] Let's cover vector retrieval...",
        )
        if st.button("Index Pasted Transcript"):
            try:
                segs = parse_pasted_transcript(raw_transcript)
                custom_doc = VideoDocument(
                    video_id="custom-transcript",
                    url="https://youtube.com",
                    title=custom_title.strip() or "Custom Transcript",
                    author="User Provided",
                    thumbnail_url="",
                    segments=segs,
                )
                _index_video(custom_doc, chunk_chars=chunk_chars)
                st.success(f"Indexed {len(segs)} segments! Switch to the Video Chat tab.")
            except Exception as exc:
                st.error(str(exc))


if __name__ == "__main__":
    main()
