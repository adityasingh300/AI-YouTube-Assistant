"""Backward-compatible facade over the upgraded src/ YouTube RAG modules."""

from __future__ import annotations

from dataclasses import dataclass

from src.assistant_engine import PROVIDER_LOCAL, answer_video_question, summarize_video
from src.video_rag import TranscriptChunk, VideoHybridRetriever, chunk_video_transcript
from src.youtube_loader import VideoDocument, load_youtube_video


@dataclass
class VideoVectorIndex:
    video: VideoDocument
    chunks: list[TranscriptChunk]
    retriever: VideoHybridRetriever


def create_vector_db_from_yt_url(video_url: str) -> tuple[VideoVectorIndex, str]:
    """Load a YouTube video transcript and build a hybrid retriever index."""
    video = load_youtube_video(video_url)
    chunks = chunk_video_transcript(video)
    retriever = VideoHybridRetriever(chunks)
    return VideoVectorIndex(video=video, chunks=chunks, retriever=retriever), video.thumbnail_url


def get_response(query: str, db: VideoVectorIndex, provider: str = PROVIDER_LOCAL) -> str:
    """Query the indexed YouTube transcript and return a grounded answer."""
    retrieved = db.retriever.retrieve(query, top_k=4)
    result = answer_video_question(query=query, video=db.video, retrieved=retrieved, provider=provider)
    return result.answer


def get_summary(db: VideoVectorIndex, provider: str = PROVIDER_LOCAL) -> str:
    """Summarize the indexed YouTube video."""
    return summarize_video(db.video, db.chunks, provider=provider).answer
