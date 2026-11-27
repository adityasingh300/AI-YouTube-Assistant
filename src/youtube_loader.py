"""YouTube URL parsing, metadata lookup, caption extraction, and sample transcript loader."""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timestamped caption segment."""

    text: str
    start_sec: float
    duration_sec: float

    @property
    def timestamp_label(self) -> str:
        return format_timestamp(self.start_sec)


@dataclass
class VideoDocument:
    """Parsed YouTube video metadata and timestamped transcript."""

    video_id: str
    url: str
    title: str
    author: str
    thumbnail_url: str
    segments: list[TranscriptSegment]

    @property
    def full_text(self) -> str:
        return " ".join(seg.text for seg in self.segments).strip()

    @property
    def duration_sec(self) -> float:
        if not self.segments:
            return 0.0
        last = self.segments[-1]
        return last.start_sec + last.duration_sec


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def build_timestamp_url(video_id: str, start_sec: float) -> str:
    """Build a direct YouTube jump URL at the given second offset."""
    sec = max(0, int(start_sec))
    if not video_id or video_id == "custom-transcript":
        return ""
    return f"https://youtu.be/{video_id}?t={sec}"


def extract_video_id(url_or_id: str) -> str:
    """Extract an 11-character YouTube video ID from standard URLs or raw IDs."""
    raw = url_or_id.strip()
    if not raw:
        raise ValueError("Please enter a YouTube URL or video ID.")

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", raw):
        return raw

    parsed = urllib.parse.urlparse(raw)
    host = parsed.netloc.lower().lstrip("www.")
    if host == "youtu.be":
        vid = parsed.path.lstrip("/").split("/")[0]
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
            return vid

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = urllib.parse.parse_qs(parsed.query)
        if "v" in qs and re.fullmatch(r"[A-Za-z0-9_-]{11}", qs["v"][0]):
            return qs["v"][0]
        path_match = re.match(r"^/(?:embed|shorts|live|v)/([A-Za-z0-9_-]{11})", parsed.path)
        if path_match:
            return path_match.group(1)

    raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id}")


def fetch_video_metadata(video_id: str) -> tuple[str, str, str]:
    """Fetch title, channel name, and thumbnail URL via YouTube oEmbed (no API key required)."""
    default_thumb = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    oembed_url = (
        "https://www.youtube.com/oembed?format=json&url="
        + urllib.parse.quote(f"https://www.youtube.com/watch?v={video_id}", safe="")
    )
    try:
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "AI-YouTube-Assistant/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (
            str(data.get("title") or f"YouTube Video ({video_id})"),
            str(data.get("author_name") or "Unknown Channel"),
            str(data.get("thumbnail_url") or default_thumb),
        )
    except Exception:
        return f"YouTube Video ({video_id})", "YouTube Creator", default_thumb


def parse_timedtext_xml(xml_content: str) -> list[TranscriptSegment]:
    """Parse YouTube timedtext XML captions into TranscriptSegments."""
    root = ET.fromstring(xml_content)
    segments: list[TranscriptSegment] = []
    for elem in root.findall(".//text"):
        raw_text = "".join(elem.itertext())
        cleaned = re.sub(r"\s+", " ", html.unescape(raw_text)).strip()
        if not cleaned:
            continue
        start = float(elem.attrib.get("start", "0") or 0.0)
        dur = float(elem.attrib.get("dur", "3") or 3.0)
        segments.append(TranscriptSegment(text=cleaned, start_sec=start, duration_sec=dur))
    return segments


def parse_pasted_transcript(raw_text: str) -> list[TranscriptSegment]:
    """Parse plain text or [MM:SS] / SRT timestamped text into TranscriptSegments."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Transcript text cannot be empty.")

    ts_pattern = re.compile(r"^\[?(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]?\s*[-–:]?\s*(.+)$")
    segments: list[TranscriptSegment] = []
    synthetic_clock = 0.0

    for line in lines:
        # Skip SRT sequence numbers & WEBVTT headers
        if line.isdigit() or line.upper() == "WEBVTT" or "-->" in line:
            continue
        match = ts_pattern.match(line)
        if match:
            hrs = int(match.group(1) or 0)
            mins = int(match.group(2))
            secs = int(match.group(3))
            text = match.group(4).strip()
            start = float(hrs * 3600 + mins * 60 + secs)
            segments.append(TranscriptSegment(text=text, start_sec=start, duration_sec=8.0))
            synthetic_clock = start + 8.0
        else:
            segments.append(TranscriptSegment(text=line, start_sec=synthetic_clock, duration_sec=8.0))
            synthetic_clock += 8.0

    return segments


def _fetch_transcript_via_page(video_id: str, languages: Sequence[str] = ("en", "en-US", "en-GB")) -> list[TranscriptSegment]:
    """Fallback caption extractor using YouTube watch page captionTracks JSON."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    req = urllib.request.Request(
        watch_url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        page_html = resp.read().decode("utf-8", errors="replace")

    match = re.search(r'"captionTracks":(\[.*?\])', page_html)
    if not match:
        raise RuntimeError("No caption tracks found on this video page.")

    tracks = json.loads(match.group(1))
    if not tracks:
        raise RuntimeError("Empty caption tracks list.")

    selected = None
    for lang in languages:
        for track in tracks:
            if track.get("languageCode") == lang:
                selected = track
                break
        if selected:
            break
    selected = selected or tracks[0]
    base_url = selected.get("baseUrl")
    if not base_url:
        raise RuntimeError("Caption track URL missing.")

    cap_req = urllib.request.Request(base_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(cap_req, timeout=10) as cap_resp:
        xml_data = cap_resp.read().decode("utf-8", errors="replace")
    return parse_timedtext_xml(xml_data)


def load_youtube_video(url_or_id: str) -> VideoDocument:
    """Load metadata and transcript segments from a YouTube URL or video ID."""
    video_id = extract_video_id(url_or_id)
    title, author, thumb = fetch_video_metadata(video_id)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    segments: list[TranscriptSegment] = []
    # Try youtube-transcript-api first if installed
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore

        raw_entries = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US", "en-GB"])
        segments = [
            TranscriptSegment(
                text=re.sub(r"\s+", " ", str(item["text"])).strip(),
                start_sec=float(item.get("start", 0.0)),
                duration_sec=float(item.get("duration", 3.0)),
            )
            for item in raw_entries
            if str(item.get("text", "")).strip()
        ]
    except Exception:
        segments = []

    if not segments:
        try:
            segments = _fetch_transcript_via_page(video_id)
        except Exception as exc:
            raise RuntimeError(
                f"Could not fetch captions for video '{video_id}' ({exc}). "
                "You can still paste the transcript in the 'Paste / Sample' tab."
            ) from exc

    return VideoDocument(
        video_id=video_id,
        url=canonical_url,
        title=title,
        author=author,
        thumbnail_url=thumb,
        segments=segments,
    )


def get_sample_video_document() -> VideoDocument:
    """Return a built-in timestamped AI Engineering lecture for instant offline demos."""
    sample_lines = [
        (0, 14, "Welcome everyone to this deep dive on Retrieval-Augmented Generation and Hybrid Search architectures."),
        (14, 16, "First, let's examine why naive fixed-character chunking often breaks semantic meaning across sentences."),
        (30, 18, "Using overlapping sentence-aware windows preserves context boundaries and prevents lost entity references."),
        (48, 20, "Second, combining dense vector embeddings with lexical BM25 keyword scoring via Reciprocal Rank Fusion dramatically boosts recall."),
        (68, 22, "For example, exact product SKUs, function names, and acronyms are caught by BM25 while conceptual paraphrases match TF-IDF and embeddings."),
        (90, 20, "Third, grounding LLM prompts with explicit chunk citations and timestamps minimizes hallucinations and improves user trust."),
        (110, 18, "Finally, evaluating your RAG pipeline with Precision@K, Recall@K, and faithfulness checks keeps quality high in production."),
        (128, 16, "Thanks for watching! Feel free to ask questions about chunking, hybrid retrieval, or evaluation metrics."),
    ]
    segments = [
        TranscriptSegment(text=text, start_sec=float(start), duration_sec=float(dur))
        for start, dur, text in sample_lines
    ]
    return VideoDocument(
        video_id="sample-rag-lecture",
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        title="Hybrid RAG & Timestamped Video Intelligence (Sample Lecture)",
        author="AI Engineering Studio",
        thumbnail_url="",
        segments=segments,
    )
