"""Automated test suite for AI YouTube Assistant."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.assistant_engine import (
    PROVIDER_GEMINI,
    PROVIDER_LOCAL,
    PROVIDER_OPENAI,
    answer_video_question,
    suggest_video_questions,
    summarize_video,
)
from src.video_rag import VideoHybridRetriever, chunk_video_transcript
from src.youtube_loader import (
    build_timestamp_url,
    extract_video_id,
    format_timestamp,
    get_sample_video_document,
    parse_pasted_transcript,
    parse_timedtext_xml,
)


def test_extract_video_id_formats() -> None:
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/_XIihESyy5g?si=abc") == "_XIihESyy5g"
    assert extract_video_id("https://www.youtube.com/shorts/abc123DEF45") == "abc123DEF45"
    assert extract_video_id("https://www.youtube.com/embed/abc123DEF45") == "abc123DEF45"
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-youtube")


def test_timestamp_formatting_and_caption_parsers() -> None:
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(3665) == "01:01:05"
    assert build_timestamp_url("abc123DEF45", 90.7) == "https://youtu.be/abc123DEF45?t=90"

    xml_data = """<?xml version="1.0" encoding="utf-8" ?>
    <transcript>
        <text start="0.5" dur="4.2">Hello &amp; welcome to LangChain.</text>
        <text start="5.0" dur="3.5">Today we build video RAG.</text>
    </transcript>"""
    xml_segs = parse_timedtext_xml(xml_data)
    assert len(xml_segs) == 2
    assert xml_segs[0].text == "Hello & welcome to LangChain."

    pasted = "[00:12] Introduction to embeddings.\n[01:05] Hybrid retrieval with BM25."
    pasted_segs = parse_pasted_transcript(pasted)
    assert len(pasted_segs) == 2
    assert pasted_segs[1].start_sec == 65.0


def test_chunking_retrieval_and_answers() -> None:
    video = get_sample_video_document()
    chunks = chunk_video_transcript(video, max_chars=260, overlap_segments=1)
    assert len(chunks) >= 3
    assert all(c.timestamp_label for c in chunks)

    retriever = VideoHybridRetriever(chunks)
    retrieved = retriever.retrieve("Why use Reciprocal Rank Fusion with BM25?", top_k=3)
    assert len(retrieved) == 3
    assert any("BM25" in r.chunk.text for r in retrieved)

    local_ans = answer_video_question(
        "Why use BM25 and Reciprocal Rank Fusion?",
        video,
        retrieved,
        provider=PROVIDER_LOCAL,
    )
    assert local_ans.provider_used == PROVIDER_LOCAL
    assert "BM25" in local_ans.answer

    # Missing key falls back safely
    no_key_ans = answer_video_question(
        "What is covered?",
        video,
        retrieved,
        provider=PROVIDER_GEMINI,
        model="gemini-2.5-flash",
        api_key="",
    )
    assert no_key_ans.provider_used == PROVIDER_LOCAL
    assert no_key_ans.fallback_notice is not None

    with patch("src.assistant_engine._call_openai", return_value="Hybrid search blends BM25 and vector embeddings [00:48]."):
        oa_ans = answer_video_question(
            "What is hybrid search?",
            video,
            retrieved,
            provider=PROVIDER_OPENAI,
            model="gpt-4o-mini",
            api_key="fake-key",
        )
        assert oa_ans.provider_used == PROVIDER_OPENAI
        assert "[00:48]" in oa_ans.answer

    summary = summarize_video(video, chunks, provider=PROVIDER_LOCAL)
    assert "Timeline Highlights" in summary.answer
    assert len(suggest_video_questions(video)) >= 2


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "main_streamlit.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    sample_btn = [b for b in at.sidebar.button if b.label == "Load Sample"][0]
    sample_btn.click().run()
    assert not at.exception

    at.chat_input[0].set_value("How does Reciprocal Rank Fusion help?").run()
    assert not at.exception
    assert len(at.chat_message) >= 2
