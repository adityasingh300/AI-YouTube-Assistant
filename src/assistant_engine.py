"""Answer synthesis, summarization, chapter extraction, and provider routing."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .video_rag import RetrievedVideoChunk, TranscriptChunk, tokenize
from .youtube_loader import VideoDocument, format_timestamp

PROVIDER_LOCAL = "Local Smart Extractive (Offline)"
PROVIDER_GEMINI = "Google Gemini"
PROVIDER_OPENAI = "OpenAI / Compatible API"
PROVIDER_HUGGINGFACE = "HuggingFace Inference API"

ALL_PROVIDERS = [
    PROVIDER_LOCAL,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_HUGGINGFACE,
]

GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]
OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "llama3.2"]
HF_MODELS = [
    "mistralai/Mistral-Nemo-Instruct-2407",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "google/flan-t5-large",
]


@dataclass(frozen=True)
class VideoAnswer:
    """Grounded answer with timestamped source citations."""

    answer: str
    provider_used: str
    model_used: str
    citations: list[RetrievedVideoChunk]
    fallback_notice: str | None = None


def _format_citation_tag(chunk: TranscriptChunk) -> str:
    start_lbl = format_timestamp(chunk.start_sec)
    if chunk.jump_url:
        return f"[[{start_lbl}]({chunk.jump_url})]"
    return f"[{start_lbl}]"


def generate_offline_video_answer(
    query: str,
    retrieved: Sequence[RetrievedVideoChunk],
    max_bullets: int = 4,
) -> str:
    """Synthesize a grounded, timestamp-cited answer offline."""
    if not retrieved:
        return "No transcript chunks are available to answer this question."

    has_signal = any(r.tfidf_score > 0.01 or r.bm25_score > 0.01 for r in retrieved)
    if not has_signal:
        top = retrieved[0].chunk
        return (
            "I could not find a strong match for that question in the video transcript. "
            f"The closest segment is at **{_format_citation_tag(top)}**."
        )

    q_terms = set(tokenize(query, remove_stopwords=True) or tokenize(query, remove_stopwords=False))
    candidates: list[tuple[float, str, TranscriptChunk]] = []
    seen: set[str] = set()

    for rank_i, item in enumerate(retrieved):
        sentences = re.split(r"(?<=[.!?])\s+", item.chunk.text.strip())
        for sent in sentences:
            cleaned = sent.strip()
            if len(cleaned) < 12:
                continue
            low = cleaned.lower()
            if low in seen:
                continue
            seen.add(low)
            s_terms = set(tokenize(cleaned, remove_stopwords=True))
            overlap = len(q_terms & s_terms) / max(1, len(q_terms))
            score = overlap * 2.0 + max(0.0, 1.0 - rank_i * 0.15) * (item.tfidf_score + item.bm25_score + 0.1)
            candidates.append((score, cleaned, item.chunk))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:max_bullets]
    if not selected:
        top = retrieved[0].chunk
        return f"From {_format_citation_tag(top)}: {top.text}"

    lines = ["Here is what the video covers on that topic:\n"]
    for _, sent, chunk in selected:
        lines.append(f"- {sent} {_format_citation_tag(chunk)}")
    return "\n".join(lines)


def _build_prompt(
    query: str,
    video: VideoDocument,
    retrieved: Sequence[RetrievedVideoChunk],
    chat_history: Sequence[Mapping[str, str]],
) -> str:
    excerpts = "\n\n".join(
        f"[{format_timestamp(r.chunk.start_sec)} - {format_timestamp(r.chunk.end_sec)}]\n{r.chunk.text}"
        for r in retrieved
    )
    history_lines = []
    for msg in list(chat_history)[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role}: {msg.get('content', '')[:300]}")
    history_str = "\n".join(history_lines) if history_lines else "None"

    return (
        f"You are AI YouTube Assistant answering questions about the video '{video.title}' by {video.author}.\n"
        "Answer strictly from the timestamped transcript excerpts below and cite timestamps like [MM:SS].\n\n"
        f"Recent Conversation:\n{history_str}\n\n"
        f"Transcript Excerpts:\n{excerpts}\n\n"
        f"Question: {query}\nAnswer:"
    )


def _call_gemini(prompt: str, model: str, api_key: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    res = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    text = getattr(res, "text", None)
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text.strip()


def _call_openai(prompt: str, model: str, api_key: str, temperature: float, base_url: str = "") -> str:
    from openai import OpenAI

    kwargs: dict[str, str] = {"api_key": api_key or "ollama"}
    if base_url.strip():
        kwargs["base_url"] = base_url.strip()
    client = OpenAI(**kwargs)
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": "Answer accurately using only the provided YouTube transcript excerpts with [MM:SS] citations."},
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI-compatible endpoint returned an empty response.")
    return content.strip()


def _call_huggingface_inference(prompt: str, model: str, token: str, temperature: float) -> str:
    url = f"https://api-inference.huggingface.co/models/{model}"
    payload = json.dumps(
        {
            "inputs": prompt,
            "parameters": {"max_new_tokens": 350, "temperature": max(temperature, 0.05)},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, list) and data and "generated_text" in data[0]:
        return str(data[0]["generated_text"]).strip()
    raise RuntimeError(f"Unexpected HuggingFace API response: {data}")


def answer_video_question(
    query: str,
    video: VideoDocument,
    retrieved: Sequence[RetrievedVideoChunk],
    provider: str = PROVIDER_LOCAL,
    model: str = "local-extractive-v1",
    api_key: str = "",
    base_url: str = "",
    temperature: float = 0.2,
    chat_history: Sequence[Mapping[str, str]] = (),
) -> VideoAnswer:
    """Answer a question about the loaded YouTube video with safe offline fallback."""
    if not retrieved:
        return VideoAnswer(
            answer="Load a YouTube video or paste a transcript first.",
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=[],
        )

    if provider == PROVIDER_LOCAL:
        return VideoAnswer(
            answer=generate_offline_video_answer(query, retrieved),
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=list(retrieved),
        )

    prompt = _build_prompt(query, video, retrieved, chat_history)

    if provider == PROVIDER_GEMINI:
        key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            return VideoAnswer(
                answer=generate_offline_video_answer(query, retrieved),
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice="No Gemini API key provided — answered in Local Smart Extractive mode.",
            )
        try:
            return VideoAnswer(
                answer=_call_gemini(prompt, model, key, temperature),
                provider_used=PROVIDER_GEMINI,
                model_used=model,
                citations=list(retrieved),
            )
        except Exception as exc:
            return VideoAnswer(
                answer=generate_offline_video_answer(query, retrieved),
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice=f"Gemini error ({exc}) — fell back to Local Smart Extractive mode.",
            )

    if provider == PROVIDER_OPENAI:
        key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        if not key and not base_url.strip():
            return VideoAnswer(
                answer=generate_offline_video_answer(query, retrieved),
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice="No OpenAI API key or custom base URL provided — answered in Local Smart Extractive mode.",
            )
        try:
            return VideoAnswer(
                answer=_call_openai(prompt, model, key, temperature, base_url),
                provider_used=PROVIDER_OPENAI,
                model_used=model,
                citations=list(retrieved),
            )
        except Exception as exc:
            return VideoAnswer(
                answer=generate_offline_video_answer(query, retrieved),
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice=f"OpenAI error ({exc}) — fell back to Local Smart Extractive mode.",
            )

    if provider == PROVIDER_HUGGINGFACE:
        token = api_key.strip() or os.environ.get("HUGGINGFACEHUB_API_TOKEN", "").strip()
        if not token:
            return VideoAnswer(
                answer=generate_offline_video_answer(query, retrieved),
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice="No HuggingFace API token provided — answered in Local Smart Extractive mode.",
            )
        try:
            return VideoAnswer(
                answer=_call_huggingface_inference(prompt, model, token, temperature),
                provider_used=PROVIDER_HUGGINGFACE,
                model_used=model,
                citations=list(retrieved),
            )
        except Exception as exc:
            return VideoAnswer(
                answer=generate_offline_video_answer(query, retrieved),
                provider_used=PROVIDER_LOCAL,
                model_used="local-extractive-v1",
                citations=list(retrieved),
                fallback_notice=f"HuggingFace error ({exc}) — fell back to Local Smart Extractive mode.",
            )

    return VideoAnswer(
        answer=generate_offline_video_answer(query, retrieved),
        provider_used=PROVIDER_LOCAL,
        model_used="local-extractive-v1",
        citations=list(retrieved),
    )


def summarize_video(
    video: VideoDocument,
    chunks: Sequence[TranscriptChunk],
    provider: str = PROVIDER_LOCAL,
    model: str = "local-extractive-v1",
    api_key: str = "",
    base_url: str = "",
) -> VideoAnswer:
    """Create an executive summary and timeline highlights for the video."""
    if not chunks:
        return VideoAnswer(
            answer="No transcript chunks available to summarize.",
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=[],
        )

    sample_n = min(6, len(chunks))
    step = max(1, len(chunks) // sample_n)
    sampled = [chunks[i] for i in range(0, len(chunks), step)][:sample_n]
    pseudo = [RetrievedVideoChunk(chunk=c, score=1.0, tfidf_score=1.0, bm25_score=1.0) for c in sampled]

    if provider == PROVIDER_LOCAL:
        bullets = []
        for item in pseudo:
            first_sent = re.split(r"(?<=[.!?])\s+", item.chunk.text.strip())[0]
            bullets.append(f"- {_format_citation_tag(item.chunk)} {first_sent}")
        duration_label = format_timestamp(video.duration_sec)
        summary = (
            f"### Video Summary: {video.title}\n"
            f"- **Channel:** {video.author} · **Duration:** ~{duration_label} · **Chunks:** {len(chunks)}\n\n"
            "**Timeline Highlights:**\n" + "\n".join(bullets)
        )
        return VideoAnswer(
            answer=summary,
            provider_used=PROVIDER_LOCAL,
            model_used="local-extractive-v1",
            citations=pseudo,
        )

    return answer_video_question(
        query="Summarize this YouTube video into a concise overview followed by key bullet points with [MM:SS] timestamps.",
        video=video,
        retrieved=pseudo,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )


def suggest_video_questions(video: VideoDocument, max_questions: int = 4) -> list[str]:
    """Generate helpful starter questions from the video's transcript keywords."""
    if not video.segments:
        return []
    counts: Counter[str] = Counter()
    for seg in video.segments[:50]:
        counts.update(t for t in tokenize(seg.text, remove_stopwords=True) if len(t) >= 4)
    topics = [t for t, _ in counts.most_common(5)]

    questions = ["Summarize the key takeaways of this video"]
    if topics:
        questions.append(f"What does the speaker say about {topics[0]}?")
    if len(topics) >= 2:
        questions.append(f"How are {topics[0]} and {topics[1]} explained?")
    if len(topics) >= 3:
        questions.append(f"Give me examples or metrics mentioned around {topics[2]}")
    return questions[:max_questions]
