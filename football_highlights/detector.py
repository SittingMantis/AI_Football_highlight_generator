"""Vision LLM backends for event detection."""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx

from .config import Backend, Settings
from .media_tools import find_ffmpeg, hidden_subprocess_kwargs
from .models import Clip, Event, EventType, FrameBatch, FrameSample
from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class DetectorError(RuntimeError):
    """Raised when the LLM backend fails to produce a usable response."""


@dataclass(frozen=True)
class LocalModelInfo:
    name: str
    supports_vision: bool | None


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class VisionBackend(ABC):
    """Abstract vision LLM backend."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        batch: FrameBatch,
        source_video: Path | str | None = None,
    ) -> list[Event]:
        """Run detection on one frame batch. Returns a list of Event."""

    def validate(self) -> None:
        """Check backend readiness before starting expensive video decoding."""


# ---------------------------------------------------------------------------
# Claude (Anthropic)
# ---------------------------------------------------------------------------


class ClaudeBackend(VisionBackend):
    name = "claude"

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise DetectorError(
                "ANTHROPIC_API_KEY is not set. Either set it in .env, "
                "or use --backend ollama for a free local model."
            )
        # Import locally so the dependency is optional at import time
        from anthropic import APIError, Anthropic

        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._api_error = APIError

    def detect(
        self,
        batch: FrameBatch,
        source_video: Path | str | None = None,
    ) -> list[Event]:
        content: list[dict[str, Any]] = []
        for frame in batch.frames:
            image_data, media_type = _image_to_b64_and_media_type(frame.path)
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data,
                    },
                }
            )
        content.append(
            {
                "type": "text",
                "text": USER_PROMPT_TEMPLATE.format(
                    n=len(batch.frames),
                    start=batch.start,
                    end=batch.end,
                    duration=batch.duration,
                )
                + _frame_timestamp_block(batch),
            }
        )

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
            )
        except self._api_error as exc:
            if exc.__class__.__name__ == "RequestTooLargeError":
                raise DetectorError(
                    "Claude rejected this batch because the images are too large. "
                    "Try --frames-per-batch 8, --frame-width 480, or --fps 0.25."
                ) from exc
            raise DetectorError(f"Claude request failed: {exc}") from exc

        text = _extract_text(response)
        return _parse_events_json(text, batch)


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------


class OllamaBackend(VisionBackend):
    name = "ollama"

    def __init__(self, base_url: str, model: str, num_ctx: int = 16384) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._num_ctx = num_ctx
        self._client = httpx.Client(timeout=300.0)

    def validate(self) -> None:
        """Fail early if Ollama is unavailable or the selected model is missing."""
        models = self.list_models()
        selected = next((model for model in models if model.name == self._model), None)
        if selected is None:
            raise DetectorError(
                f"Ollama is running, but model '{self._model}' is not installed. "
                f"In PowerShell run: ollama pull {self._model}"
            )
        if selected.supports_vision is not True:
            raise DetectorError(
                f"Model '{self._model}' is installed, but Ollama does not confirm image/vision support. "
                "Choose a model marked 'visión OK' or update Ollama and refresh the model list."
            )
        if self._model.startswith("qwen3-vl:"):
            try:
                version_response = self._client.get(
                    f"{self._base_url}/api/version", timeout=8.0
                )
                version_response.raise_for_status()
                version_text = str(version_response.json().get("version", ""))
                parts = [int(part) for part in re.findall(r"\d+", version_text)[:3]]
                version = tuple((parts + [0, 0, 0])[:3]) if parts else ()
            except (httpx.HTTPError, ValueError):
                version = ()
            if version and version < (0, 12, 7):
                raise DetectorError(
                    f"{self._model} requires Ollama 0.12.7 or newer; detected {version_text}. "
                    "Update Ollama, then refresh the model list."
                )

    def list_models(self) -> list[LocalModelInfo]:
        """List installed Ollama models and detect image support via /api/show."""
        try:
            response = self._client.get(f"{self._base_url}/api/tags", timeout=8.0)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise DetectorError(
                    f"The service at {self._base_url} returned 404 for Ollama's /api/tags. "
                    "Check that OLLAMA_BASE_URL points to a running Ollama server."
                ) from exc
            raise DetectorError(
                f"Ollama readiness check failed with HTTP {exc.response.status_code}: "
                f"{exc.response.text[:500]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise DetectorError(
                f"Cannot connect to Ollama at {self._base_url}: {exc}. "
                "Start Ollama and retry."
            ) from exc

        result: list[LocalModelInfo] = []
        for item in response.json().get("models", []):
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if not name:
                continue
            try:
                detail = self._client.post(
                    f"{self._base_url}/api/show",
                    json={"model": name},
                    timeout=8.0,
                )
                detail.raise_for_status()
                capabilities = detail.json().get("capabilities", [])
                supports_vision = "vision" in capabilities
            except (httpx.HTTPError, ValueError):
                supports_vision = None
            result.append(LocalModelInfo(name=name, supports_vision=supports_vision))
        return result

    def detect(
        self,
        batch: FrameBatch,
        source_video: Path | str | None = None,
    ) -> list[Event]:
        images_b64 = [_image_to_b64_and_media_type(f.path)[0] for f in batch.frames]
        prompt = (
            SYSTEM_PROMPT
            + "\n\n"
            + USER_PROMPT_TEMPLATE.format(
                n=len(batch.frames),
                start=batch.start,
                end=batch.end,
                duration=batch.duration,
            )
            + _frame_timestamp_block(batch)
        )

        payload = {
            "model": self._model,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            "format": "json",
            "options": {"num_ctx": self._num_ctx, "temperature": 0},
        }
        try:
            r = self._client.post(f"{self._base_url}/api/generate", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            response_detail = ""
            response = getattr(exc, "response", None)
            if response is not None and response.text:
                response_detail = f" Server response: {response.text[:500]}"
                if "context size" in response.text.lower():
                    raise DetectorError(
                        f"Ollama rechazó el lote porque su contexto es insuficiente. "
                        f"El proyecto solicita {self._num_ctx} tokens; reduce FRAMES_PER_BATCH "
                        "o aumenta OLLAMA_NUM_CTX si el equipo tiene memoria suficiente."
                        f"{response_detail}"
                    ) from exc
            raise DetectorError(
                f"Ollama request failed: {exc}.{response_detail} "
                f"Make sure `ollama serve` is running and the model "
                f"'{self._model}' is pulled (`ollama pull {self._model}`)."
            ) from exc

        data = r.json()
        text = data.get("response", "")
        events = _parse_events_json(text, batch)
        if source_video:
            edge_goals = [
                event for event in events
                if event.event_type == EventType.GOAL
                and (event.timestamp - batch.start <= 2 or batch.end - event.timestamp <= 2)
            ]
            recovered = self._check_score_change(
                batch, Path(source_video), confirm_across_boundary=not edge_goals,
                recover_hidden_score=True,
            )
            if recovered is None and edge_goals:
                extended = batch.model_copy(update={
                    "start": max(0.0, batch.start - 5),
                    "end": batch.end + 5,
                })
                recovered = self._check_score_change(extended, Path(source_video))
                if recovered:
                    events = [event for event in events if event not in edge_goals]
            if recovered:
                events = [e for e in events if e.event_type != EventType.GOAL
                          or abs(e.timestamp - recovered.timestamp) > 5]
                events.append(recovered)
        return events

    def refine_goal_clip(
        self, clip: Clip, frames: list[FrameSample], source_video: Path | None = None,
    ) -> Clip:
        """Review one curated goal without changing the set of detected events."""
        if clip.event_type != EventType.GOAL:
            return clip
        if source_video is not None and clip.first_goal_timestamp is not None:
            with TemporaryDirectory(prefix="football_goal_") as folder:
                selected = _sample_goal_finish(source_video, clip, Path(folder))
                if len(selected) >= 4:
                    reviewed = self._review_goal_finish(clip, selected)
                    return _trim_center_transition(source_video, clip, reviewed)
        if clip.source_event_count != 1:
            return clip
        lead = [frame for frame in frames if clip.start <= frame.timestamp < clip.end - 7]
        tail = [frame for frame in frames if clip.end - 7 <= frame.timestamp <= clip.end + 1]
        # Preserve early build-up context and reserve most images for the outcome.
        if len(lead) > 3:
            lead = [lead[0], lead[len(lead) // 2], lead[-1]]
        if len(tail) > 9:
            tail = [tail[round(i * (len(tail) - 1) / 8)] for i in range(9)]
        selected = lead + tail
        if len(selected) < 4:
            return clip
        try:
            images = [_image_to_b64_and_media_type(frame.path)[0] for frame in selected]
            result = self._client.post(f"{self._base_url}/api/generate", json={
                "model": self._model, "images": images, "format": "json", "stream": False,
                "options": {"temperature": 0, "num_ctx": self._num_ctx, "num_predict": 180},
                "prompt": (
                    "Review the boundaries of one EA FC goal in these chronological frames. "
                    "Return JSON with keys buildup, goal and restart. Values are 1-based "
                    "image numbers or null. Use null if unsure. buildup is the first visible "
                    "pass, carry or recovery in the scoring team's continuous attack. "
                    "Use null if the attack is already underway in the first image. "
                    "goal is a frame visibly showing the scored goal or its immediate reaction "
                    "at the goalmouth. restart is the first frame showing a transition to "
                    "players lined up at the center circle to restart after that goal. "
                    "Midfield play during the attack does not count as a restart. "
                    "Only report restart if the goal is visible earlier in the sequence. "
                    "Do not infer a goal or timing from a scoreboard number alone."
                ),
            })
            result.raise_for_status()
            boundaries = json.loads(result.json()["response"])
        except (DetectorError, OSError, httpx.HTTPError, KeyError, TypeError, ValueError):
            return clip
        return _trim_confirmed_boundaries(clip, selected, boundaries)

    def _review_goal_finish(self, clip: Clip, frames: list[FrameSample]) -> Clip:
        try:
            result = self._client.post(f"{self._base_url}/api/generate", json={
                "model": self._model,
                "images": [_image_to_b64_and_media_type(frame.path)[0] for frame in frames],
                "format": "json", "stream": False,
                "options": {"temperature": 0, "num_ctx": self._num_ctx, "num_predict": 180},
                "prompt": (
                    "These are consecutive frames around a goal in an EA SPORTS FC match, "
                    "ordered oldest first at half-second intervals. Identify the FIRST "
                    "live scoring shot, before any replay. Return JSON with keys goal "
                    "and interruption, using 1-based IMAGE NUMBERS or null. goal is the "
                    "first image with the ball in the goal or an unmistakable immediate "
                    "reaction on the pitch. interruption is the FIRST image after the "
                    "goal with a pause menu, replay wipe or replay camera, or a switch "
                    "or crossfade back to the center circle for kickoff. A half-visible "
                    "center circle superimposed on the goalmouth already counts. "
                    "An on-pitch reaction with the live broadcast camera unchanged is "
                    "not an interruption. If no interruption is visible, use null. "
                    "Return only the JSON."
                ),
            })
            result.raise_for_status()
            boundaries = json.loads(result.json()["response"])
        except (DetectorError, OSError, httpx.HTTPError, KeyError, TypeError, ValueError):
            return clip
        return _trim_goal_finish(clip, frames, boundaries)

    def _read_scores(self, video: Path, first: float, last: float) -> tuple[dict, dict] | None:
        images = _scoreboard_crops(video, first, last)
        if len(images) != 2:
            return None
        payload = {
            "model": self._model, "images": images,
            "prompt": (
                "Read the two football scoreboards in order. For each image return a JSON "
                "object mapping both three-character team codes to their integer goals. "
                "Preserve digits in team codes, for example M10. Ignore "
                "the match clock. Return a JSON object with keys before and after. Use null "
                "if unreadable."
            ),
            "options": {"temperature": 0, "num_ctx": self._num_ctx, "num_predict": 150},
            "format": "json", "stream": False,
        }
        try:
            response = self._client.post(f"{self._base_url}/api/generate", json=payload)
            response.raise_for_status()
            pair = json.loads(response.json()["response"])
            before, after = pair["before"], pair["after"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None
        for score in (before, after):
            if not isinstance(score, dict) or len(score) != 2 or "PAL" not in score:
                return None
            if any(not re.fullmatch(r"(?=[A-Z0-9]*[A-Z])[A-Z0-9]{3}", team)
                   or type(n) is not int
                   or not 0 <= n <= 99 for team, n in score.items()):
                return None
        if before.keys() != after.keys():
            return None
        return before, after

    def _check_score_change(
        self, batch: FrameBatch, video: Path, *, confirm_across_boundary: bool = True,
        recover_hidden_score: bool = False,
    ) -> Event | None:
        if not 3 <= batch.duration <= 30:
            return None
        start, end = batch.start, batch.end
        pair = self._read_scores(video, start, end)
        if pair is None and recover_hidden_score and start >= 4 and batch.duration >= 7:
            # The HUD can disappear near the end of a batch. Sample the
            # overlap at a phase that straddles the boundary instead.
            start, end = start - 4, start + 3
            pair = self._read_scores(video, start, end)
        if not pair:
            return None
        before, after = pair
        scoring_team = next(
            (team for team in before if after == {**before, team: before[team] + 1}),
            None,
        )
        if scoring_team is None:
            return None
        # Require two separate samples on either side of the change.
        lo, hi = start + 1, end - 1
        confirmation = self._read_scores(video, lo, hi)
        if confirmation is None and hi - lo >= 3:
            lo, hi = lo + 1, hi - 1
            confirmation = self._read_scores(video, lo, hi)
        # A change in the overlap can leave the inner samples on the same
        # score. Confirm the missing side beyond the corresponding edge.
        if confirm_across_boundary:
            if confirmation == (before, before):
                hi = end + 1
                confirmation = self._read_scores(video, lo, hi)
            elif confirmation == (after, after) and start >= 1:
                lo = start - 1
                confirmation = self._read_scores(video, lo, hi)
        if confirmation != pair:
            return None
        while hi - lo > 1:
            mid = lo + (hi - lo) // 2
            scores = self._read_scores(video, mid, mid + 1)
            if scores == pair:
                hi = mid + 1
                break
            if scores == (before, before):
                lo = mid + 1
            elif scores == (after, after):
                hi = mid
            elif scores is None:
                # The updated score can briefly appear before the celebration
                # hides it. Look for that frame before extending into the restart.
                finish = (lo + hi) / 2
                action_end = hi
                for offset in (2, 3, 4):
                    candidate = lo + offset
                    if candidate >= mid:
                        break
                    if self._read_scores(video, lo, candidate) == pair:
                        action_end = candidate + 0.25
                        finish = max(lo, action_end - 1.5)
                        break
                rival = next(team for team in before if team != "PAL")
                return Event(
                    timestamp=finish, action_start=max(0.0, lo - 5),
                    action_end=action_end, event_type=EventType.GOAL, importance=5,
                    score_after=after,
                    teams=[scoring_team], description=(
                        f"Gol de {scoring_team} según el marcador "
                        f"(PAL {after['PAL']}-{after[rival]} {rival})."
                    ),
                )
            else:
                return None
        # The observed HUD updates about three seconds after the finish.
        finish = max(0.0, hi - 3)
        rival = next(team for team in before if team != "PAL")
        return Event(
            timestamp=finish, action_start=max(0.0, finish - 5),
            action_end=finish + 1.5, event_type=EventType.GOAL, importance=5,
            score_after=after,
            teams=[scoring_team], description=(
                f"Gol de {scoring_team} según el marcador (PAL {after['PAL']}-{after[rival]} {rival})."
            ),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_goal_finish(video: Path, clip: Clip, directory: Path) -> list[FrameSample]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg or clip.first_goal_timestamp is None:
        return []
    start = max(clip.start, math.floor(clip.first_goal_timestamp * 2) / 2 - 2)
    pattern = directory / "frame_%02d.jpg"
    try:
        subprocess.run(
            [ffmpeg, "-y", "-nostdin", "-loglevel", "error", "-ss", str(start),
             "-i", str(video), "-map", "0:v:0",
             "-vf", "fps=2:round=up,scale='min(480,iw)':-2",
             "-frames:v", "12", "-q:v", "3", str(pattern)],
            check=True, capture_output=True, timeout=30, **hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        FrameSample(timestamp=start + offset / 2, path=str(path))
        for offset, path in enumerate(sorted(directory.glob("frame_*.jpg")))
    ]


def _trim_goal_finish(clip: Clip, frames: list[FrameSample], boundaries: object) -> Clip:
    if not isinstance(boundaries, dict):
        return clip
    goal = boundaries.get("goal")
    stop = boundaries.get("interruption")
    if type(goal) is not int or type(stop) is not int or not 1 <= goal < stop <= len(frames):
        return clip
    goal_time = frames[goal - 1].timestamp
    stop_time = frames[stop - 1].timestamp
    if not clip.start <= goal_time < clip.end:
        return clip
    # The model can name the first clear restart view halfway through a
    # dissolve. Allow for one sample of delay as well as that dissolve.
    anchor = clip.first_goal_timestamp if clip.first_goal_timestamp is not None else goal_time
    earliest_end = max(clip.start, min(anchor, goal_time) + 0.35)
    end = min(clip.end, max(earliest_end, stop_time - 0.85))
    return clip.model_copy(update={"end": end})


def _trim_center_transition(video: Path, clip: Clip, reviewed: Clip) -> Clip:
    """Detect the stationary midfield view even during a video dissolve."""
    ffmpeg = find_ffmpeg()
    goal = clip.first_goal_timestamp
    if not ffmpeg or goal is None or not clip.score_after or clip.end <= goal + 0.6:
        return reviewed
    start = goal + 0.35
    try:
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-loglevel", "error", "-ss", f"{start:.3f}",
             "-i", str(video), "-t", f"{min(clip.end - start + 1.05, 4):.3f}",
             "-map", "0:v:0", "-vf", "fps=10:round=up,scale=320:180,format=gray",
             "-f", "rawvideo", "pipe:1"],
            check=True, capture_output=True, timeout=20, **hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return reviewed
    offset = _center_transition_offset(result.stdout)
    if offset is None:
        return reviewed
    return _apply_center_cut(clip, reviewed, start + offset)


def _apply_center_cut(clip: Clip, reviewed: Clip, center_at: float) -> Clip:
    if clip.first_goal_timestamp is None:
        return reviewed
    end = round(min(clip.end, max(clip.first_goal_timestamp + 0.35, center_at - 0.4)), 3)
    if reviewed.end < end - 0.95:
        # A clearly earlier interruption can be a pause or the start of a replay.
        return reviewed
    return reviewed.model_copy(update={"end": end})


def _center_transition_offset(frames: bytes) -> float | None:
    width, height = 320, 180
    frame_size = width * height
    center_run = 0
    before_center = False
    for i in range(len(frames) // frame_size):
        frame = memoryview(frames)[i * frame_size:(i + 1) * frame_size]
        # A kickoff holds the bright halfway line almost vertically through
        # the middle of the image. Require a switch and several stable frames.
        has_line = any(
            sum(
                max(frame[y * width + x - 1:y * width + x + 2])
                - max(frame[y * width + x - 4], frame[y * width + x + 4]) >= 12
                for y in range(40, 145, 2)
            ) >= 42
            for x in range(156, 165)
        )
        if not has_line:
            before_center = True
            center_run = 0
        elif before_center:
            center_run += 1
            if center_run == 4:
                return (i - 3) / 10
    return None


def _trim_confirmed_boundaries(clip: Clip, frames: list[FrameSample], boundaries: object) -> Clip:
    if not isinstance(boundaries, dict):
        return clip

    def index(key: str) -> int | None:
        value = boundaries.get(key)
        if type(value) is int and 1 <= value <= len(frames):
            return value - 1
        return None

    goal = index("goal")
    if goal is None or not clip.end - 6 <= frames[goal].timestamp <= clip.end:
        return clip
    start, end = clip.start, clip.end
    buildup, restart = index("buildup"), index("restart")
    if buildup is not None and 0 < buildup < goal:
        start = max(start, min(start + 5.0, frames[buildup].timestamp - 2.0))
    if restart is not None and restart >= goal + 2:
        # Keep the last observed frame before the camera moves to midfield.
        end = min(end, frames[restart - 1].timestamp)
    if end - start < 4:
        return clip
    return clip.model_copy(update={"start": start, "end": end})


def _image_to_b64_and_media_type(path: str | None) -> tuple[str, str]:
    if not path:
        raise DetectorError("Frame has no on-disk path; cannot encode.")
    image_path = Path(path)
    suffix = image_path.suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix)
    if media_type is None:
        raise DetectorError(f"Unsupported frame image type: {suffix or '(none)'}")
    data = base64.standard_b64encode(image_path.read_bytes()).decode("ascii")
    return data, media_type


def _scoreboard_crops(video: Path, first: float, last: float) -> list[str]:
    """Crop before resizing. Only two PNGs are kept in memory per request."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg or not video.is_file():
        return []
    images = []
    for timestamp in (first, last):
        try:
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-loglevel", "error", "-ss", f"{timestamp:.3f}",
                 "-i", str(video), "-vf",
                 "crop=iw*0.15:ih*0.14:iw*0.025:ih*0.025,scale=256:144:flags=neighbor",
                 "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"],
                check=True, capture_output=True, timeout=15, **hidden_subprocess_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if not result.stdout:
            return []
        images.append(base64.b64encode(result.stdout).decode("ascii"))
    return images


def _frame_timestamp_block(batch: FrameBatch) -> str:
    """Per-frame timestamp legend so the LLM can map images to seconds."""
    lines = ["", "Frame timestamps (in seconds):"]
    for i, f in enumerate(batch.frames):
        lines.append(f"  Frame {i + 1}: t={f.timestamp:.1f}s")
    return "\n".join(lines)


def _extract_text(response: Any) -> str:
    """Pull the text content out of an Anthropic Message response."""
    parts: list[str] = []
    for block in getattr(response, "content", []):
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    text = "\n".join(parts).strip()
    if not text:
        raise DetectorError("LLM returned an empty response.")
    return text


def _parse_events_json(text: str, batch: FrameBatch) -> list[Event]:
    """Robustly extract the events array from a possibly chatty LLM response."""
    for candidate in _json_candidates(text):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    else:
        raise DetectorError(f"Could not parse JSON from LLM response:\n{text[:500]}")

    if isinstance(data, list):
        raw_events = data
    else:
        raw_events = data.get("events", [])
    if not isinstance(raw_events, list):
        raise DetectorError("LLM JSON did not contain an 'events' list.")

    events: list[Event] = []
    for raw in raw_events:
        try:
            ev = _coerce_event(raw, batch)
            if ev is not None:
                events.append(ev)
        except Exception as exc:  # noqa: BLE001 - skip bad rows
            # Skip rows the LLM got wrong; don't fail the whole batch.
            print(f"  [warn] skipped malformed event: {exc}")
            continue
    return events


def _json_candidates(text: str) -> list[str]:
    """Return likely complete JSON snippets from a model response."""
    candidates = [text.strip()]

    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates.extend(snippet.strip() for snippet in fenced)

    candidates.extend(_balanced_json_snippets(text, "{", "}"))
    candidates.extend(_balanced_json_snippets(text, "[", "]"))

    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _balanced_json_snippets(text: str, opener: str, closer: str) -> list[str]:
    """Extract complete top-level JSON-looking snippets without greedy regex."""
    snippets: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escape = False

    for i, char in enumerate(text):
        if escape:
            escape = False
            continue
        if char == "\\" and in_string:
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if char == opener:
            if depth == 0:
                start = i
            depth += 1
        elif char == closer and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                snippets.append(text[start : i + 1])
                start = None

    return snippets


def _coerce_event(raw: dict[str, Any], batch: FrameBatch) -> Event | None:
    if "timestamp" not in raw or "event_type" not in raw:
        return None
    try:
        ts = float(raw["timestamp"])
    except (TypeError, ValueError):
        return None

    # Clamp timestamp to the batch window
    ts = max(batch.start, min(ts, batch.end))

    et_raw = str(raw["event_type"]).strip().lower()
    try:
        event_type = EventType(et_raw)
    except ValueError:
        # Map common misspellings
        aliases = {
            "shot": EventType.SHOT_ON_TARGET,
            "shot_saved": EventType.SAVE,
            "corner": EventType.OTHER,
            "foul": EventType.CONTROVERSIAL,
            "offside": EventType.OTHER,
        }
        event_type = aliases.get(et_raw, EventType.OTHER)

    try:
        importance = int(raw.get("importance", 3))
    except (TypeError, ValueError):
        importance = 3
    importance = max(1, min(5, importance))

    description = str(raw.get("description", "")).strip() or "Jugada destacada."
    if len(description) > 500:
        description = description[:497] + "..."

    players = raw.get("players") or []
    teams = raw.get("teams") or []
    if not isinstance(players, list):
        players = [str(players)]
    if not isinstance(teams, list):
        teams = [str(teams)]
    players = [str(p) for p in players][:10]
    teams = [str(t) for t in teams][:4]

    def _optional_time(key: str) -> float | None:
        value = raw.get(key)
        if value is None:
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return max(batch.start, min(parsed, batch.end))

    action_start = _optional_time("action_start")
    action_end = _optional_time("action_end")
    if action_start is not None and action_end is not None and action_end < action_start:
        action_start, action_end = action_end, action_start

    return Event(
        timestamp=ts,
        action_start=action_start,
        action_end=action_end,
        event_type=event_type,
        importance=importance,
        description=description,
        players=players,
        teams=teams,
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_backend(settings: Settings) -> VisionBackend:
    if settings.backend is Backend.CLAUDE:
        return ClaudeBackend(
            api_key=settings.anthropic_api_key or "",
            model=settings.claude_model,
        )
    if settings.backend is Backend.OLLAMA:
        return OllamaBackend(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            num_ctx=settings.ollama_num_ctx,
        )
    raise DetectorError(f"Unknown backend: {settings.backend}")
