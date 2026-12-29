"""Tests for detector response parsing."""

from __future__ import annotations

import json

import pytest
import httpx

from football_highlights.detector import (
    DetectorError,
    OllamaBackend,
    _parse_events_json,
    _scoreboard_crops,
)
from football_highlights.models import EventType, FrameBatch, FrameSample


def _batch() -> FrameBatch:
    return FrameBatch(
        start=10,
        end=20,
        frames=[
            FrameSample(timestamp=10, path="frame_1.png"),
            FrameSample(timestamp=20, path="frame_2.png"),
        ],
    )


def test_parse_events_json_object() -> None:
    events = _parse_events_json(
        """
        {
          "events": [
            {
              "timestamp": 12,
              "event_type": "goal",
              "importance": 5,
              "description": "Shot into the bottom corner.",
              "players": ["9"],
              "teams": ["home"]
            }
          ]
        }
        """,
        _batch(),
    )

    assert len(events) == 1
    assert events[0].event_type is EventType.GOAL
    assert events[0].timestamp == 12


def test_parse_events_json_bare_array() -> None:
    events = _parse_events_json(
        """
        [
          {
            "timestamp": 25,
            "event_type": "foul",
            "importance": "4",
            "description": "Late challenge near the penalty area."
          }
        ]
        """,
        _batch(),
    )

    assert len(events) == 1
    assert events[0].event_type is EventType.CONTROVERSIAL
    assert events[0].timestamp == 20
    assert events[0].importance == 4


def test_parse_events_json_uses_first_complete_fenced_block() -> None:
    batch = FrameBatch(
        start=1280,
        end=1310,
        frames=[
            FrameSample(timestamp=1280, path="frame_1.png"),
            FrameSample(timestamp=1310, path="frame_2.png"),
        ],
    )
    response = """
    ```json
    {
      "events": [
        {
          "timestamp": 1351,
          "event_type": "controversial",
          "importance": 3,
          "description": "Possible handball near the touchline.",
          "players": ["11", "3"],
          "teams": ["Barcelona", "Real Madrid"]
        }
      ]
    }
    ```

    Wait, let me recalibrate. The frame timestamps are 1280-1310s.

    ```json
    {
      "events": [
    """

    events = _parse_events_json(response, batch)

    assert len(events) == 1
    assert events[0].event_type is EventType.CONTROVERSIAL
    assert events[0].timestamp == 1310


def test_parse_events_json_rejects_non_json() -> None:
    with pytest.raises(DetectorError):
        _parse_events_json("No events here.", _batch())


def test_parse_event_action_boundaries() -> None:
    events = _parse_events_json(
        '{"events":[{"timestamp":15,"action_start":11,"action_end":18,'
        '"event_type":"goal","importance":5,"description":"Goal"}]}',
        _batch(),
    )
    assert len(events) == 1
    assert events[0].action_start == 11
    assert events[0].action_end == 18


def test_ollama_validate_reports_missing_model() -> None:
    backend = OllamaBackend("http://localhost:11434", "qwen3-vl:8b-instruct-q4_K_M")
    backend._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(200, json={"models": []})
        )
    )

    with pytest.raises(DetectorError, match="ollama pull qwen3-vl:8b-instruct-q4_K_M"):
        backend.validate()


def test_ollama_validate_reports_wrong_server_route() -> None:
    backend = OllamaBackend("http://localhost:11434", "qwen3-vl:8b-instruct-q4_K_M")
    backend._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(404, text="not an Ollama API")
        )
    )

    with pytest.raises(DetectorError, match="returned 404"):
        backend.validate()


def test_ollama_validate_accepts_installed_vision_model() -> None:
    model_name = "qwen3-vl:8b-instruct-q4_K_M"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": model_name}]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.12.7"})
        return httpx.Response(200, json={"capabilities": ["completion", "vision"]})

    backend = OllamaBackend("http://localhost:11434", model_name)
    backend._client = httpx.Client(transport=httpx.MockTransport(handler))

    backend.validate()


def test_ollama_validate_requires_new_enough_version_for_qwen3_vl() -> None:
    model_name = "qwen3-vl:8b-instruct-q4_K_M"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": model_name}]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.12.6"})
        return httpx.Response(200, json={"capabilities": ["completion", "vision"]})

    backend = OllamaBackend("http://localhost:11434", model_name)
    backend._client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(DetectorError, match="requires Ollama 0.12.7 or newer"):
        backend.validate()


def test_ollama_detect_sends_configured_context_size_without_scoreboard_crops(
    tmp_path, monkeypatch
) -> None:
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"not a real jpeg; only testing request construction")
    observed: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        observed.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "{\"events\": []}"})

    backend = OllamaBackend(
        "http://localhost:11434",
        "qwen3-vl:8b-instruct-q4_K_M",
        num_ctx=16384,
    )
    backend._client = httpx.Client(transport=httpx.MockTransport(handler))
    batch = FrameBatch(
        start=0,
        end=0,
        frames=[FrameSample(timestamp=0, path=str(image))],
    )

    assert backend.detect(batch) == []
    assert observed["options"] == {"num_ctx": 16384, "temperature": 0}
    assert len(observed["images"]) == 1


def test_scoreboard_crops_from_video(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    video = tmp_path / "source.mp4"
    video.touch()
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return CompletedProcess(command, 0, stdout=b"image")

    monkeypatch.setattr("football_highlights.detector.find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr("football_highlights.detector.subprocess.run", run)
    assert len(_scoreboard_crops(video, 30, 41)) == 2
    assert [cmd[cmd.index("-ss") + 1] for cmd in commands] == ["30.000", "41.000"]
    assert all(cmd[cmd.index("-i") + 1] == str(video) for cmd in commands)


def test_confirmed_goal_and_overlap(monkeypatch):
    from football_highlights.curation import curate
    backend = OllamaBackend("http://localhost", "local")
    def score(t):
        return {"PAL": int(t >= 40), "LOS": 2}

    monkeypatch.setattr(backend, "_read_scores", lambda v, a, b: (score(a), score(b)))
    goals = [backend._check_score_change(FrameBatch(start=t, end=t+11, frames=[]), None)
             for t in (30, 33)]
    assert [g.timestamp for g in goals] == [37, 37]
    clips = curate(goals)
    assert len(clips) == 1
    assert (clips[0].start, clips[0].end) == (24, 38.5)


def test_score_change_in_overlap_is_confirmed_beyond_batch_edges(monkeypatch):
    from football_highlights.curation import curate

    backend = OllamaBackend("http://localhost", "local")

    def score(timestamp):
        return {"PAL": 0, "M10": 1 if timestamp < 251 else 2}

    monkeypatch.setattr(backend, "_read_scores", lambda video, a, b: (score(a), score(b)))
    goals = [
        backend._check_score_change(FrameBatch(start=start, end=start + 11, frames=[]), None)
        for start in (240, 250)
    ]
    assert all(goal is not None and goal.teams == ["M10"] for goal in goals)
    clip, = curate(goals)
    assert (clip.start, clip.end) == (235, 249.5)


def test_score_briefly_visible_before_halftime_is_recovered(monkeypatch):
    backend = OllamaBackend("http://localhost", "local")
    readings = {
        266: {"PAL": 2, "PAR": 4}, 267: {"PAL": 2, "PAR": 4},
        269: {"PAL": 2, "PAR": 4}, 270: {"PAL": 2, "PAR": 4},
        271: {"PAL": 2, "PAR": 4}, 272: {"PAL": 3, "PAR": 4},
        273: {"PAL": 3, "PAR": 4},
    }

    def read(video, first, last):
        if first not in readings or last not in readings:
            return None
        return readings[first], readings[last]

    monkeypatch.setattr(backend, "_read_scores", read)
    batch = FrameBatch(start=270, end=281, frames=[])
    goal = backend._check_score_change(batch, None, recover_hidden_score=True)
    assert goal is not None
    assert (goal.timestamp, goal.action_end, goal.score_after) == (269, 270.5, {"PAL": 3, "PAR": 4})


def test_scoreboard_hidden_during_celebration_preserves_goal(monkeypatch):
    backend = OllamaBackend("http://localhost", "local")
    before = {"PAL": 1, "LOS": 0}
    after = {"PAL": 2, "LOS": 0}

    def read(video, first, last):
        if first >= 242 and first < 248:
            return None
        return (before if first < 242 else after, before if last < 248 else after)

    monkeypatch.setattr(backend, "_read_scores", read)
    event = backend._check_score_change(FrameBatch(start=240, end=251, frames=[]), None)
    assert event is not None
    assert event.teams == ["PAL"]
    assert event.action_start <= 240
    assert event.action_end >= 248


def test_updated_score_before_hidden_hud_shortens_goal_clip(monkeypatch):
    from football_highlights.curation import curate

    backend = OllamaBackend("http://localhost", "local")
    before = {"PAL": 1, "LOS": 0}
    after = {"PAL": 2, "LOS": 0}

    def score(timestamp):
        if 245 <= timestamp <= 247:
            return None
        return before if timestamp < 244 else after

    def read(video, first, last):
        left, right = score(first), score(last)
        return (left, right) if left is not None and right is not None else None

    monkeypatch.setattr(backend, "_read_scores", read)
    event = backend._check_score_change(FrameBatch(start=240, end=251, frames=[]), None)
    assert event is not None
    clip, = curate([event])
    assert (clip.start, clip.end) == (228, 244.25)


@pytest.mark.parametrize("after", [
    {"PAL": 0, "LOS": 2}, {"PAL": 2, "LOS": 2},
    {"PAL": 1, "ABC": 2}, {"PAL": True, "LOS": 2}, None,
    {"PAL": 1, "LOS": 2},  # second reading contradicts the first
])
def test_unconfirmed_score_ignored(monkeypatch, after):
    backend = OllamaBackend("http://localhost", "local")
    monkeypatch.setattr("football_highlights.detector._scoreboard_crops", lambda *args: ["a", "b"])
    before = {"PAL": 0, "LOS": 2}
    readings = iter([after])

    def handler(request):
        result = {"before": before, "after": next(readings, before)}
        return httpx.Response(200, json={"response": json.dumps(result)})

    backend._client = httpx.Client(transport=httpx.MockTransport(handler))
    assert backend._check_score_change(_batch(), None) is None


def test_confirmed_rival_goal_replaces_nearby_visual_goal(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"test")
    backend = OllamaBackend("http://localhost", "local")
    backend._client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"response": json.dumps({"events": [
            {"timestamp": 37, "event_type": "goal"},
            {"timestamp": 41, "event_type": "shot_on_target"},
        ]})})
    ))

    def score(timestamp):
        return {"PAL": 0, "LOS": 3 if timestamp >= 40 else 2}

    monkeypatch.setattr(backend, "_read_scores", lambda video, a, b: (score(a), score(b)))
    batch = FrameBatch(start=30, end=45, frames=[FrameSample(timestamp=37, path=str(image))])
    events = backend.detect(batch, image)
    assert [event.event_type.value for event in events] == ["shot_on_target", "goal"]
    assert events[1].teams == ["LOS"]


def test_edge_goal_uses_extended_score_window(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"test")
    backend = OllamaBackend("http://localhost", "local")
    backend._client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"response": json.dumps({"events": [
            {"timestamp": 310, "event_type": "goal"},
        ]})})
    ))
    def score(timestamp):
        return {"PAL": 2, "LOS": int(timestamp >= 321)}
    monkeypatch.setattr(backend, "_read_scores", lambda video, a, b: (score(a), score(b)))
    batch = FrameBatch(start=310, end=321, frames=[FrameSample(timestamp=310, path=str(image))])
    events = backend.detect(batch, image)
    assert len(events) == 1
    assert events[0].teams == ["LOS"]
    assert events[0].timestamp == 318


def test_score_reader_preserves_alphanumeric_team_codes(monkeypatch):
    backend = OllamaBackend("http://localhost", "local")
    monkeypatch.setattr("football_highlights.detector._scoreboard_crops", lambda *args: ["a", "b"])
    before, after = {"PAL": 0, "M10": 1}, {"PAL": 0, "M10": 2}
    backend._client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={
            "response": json.dumps({"before": before, "after": after}),
        })
    ))
    assert backend._read_scores(None, 0, 10) == (before, after)


def test_boundary_review_requires_visible_goal_before_restart():
    from football_highlights.detector import _trim_confirmed_boundaries
    from football_highlights.models import Clip

    clip = Clip(start=100, end=114, event_type="goal", importance=5, description="Gol")
    frames = [FrameSample(timestamp=t) for t in (100, 103, 105, 108, 110, 111, 112, 113, 114)]
    revised = _trim_confirmed_boundaries(clip, frames, {"buildup": 3, "goal": 6, "restart": 8})
    assert (revised.start, revised.end) == (103, 112)
    assert _trim_confirmed_boundaries(clip, frames, {"buildup": 3, "goal": None, "restart": 8}) == clip
    assert _trim_confirmed_boundaries(clip, frames, {"goal": 9, "restart": 8}) == clip


def test_finish_review_cuts_merged_goal_at_first_interruption():
    from football_highlights.detector import _trim_goal_finish
    from football_highlights.models import Clip

    clip = Clip(start=165, end=193.5, event_type="goal", importance=5,
                description="Gol de RBB", source_event_count=2, first_goal_timestamp=176)
    frames = [FrameSample(timestamp=174 + i / 2) for i in range(12)]
    result = _trim_goal_finish(clip, frames, {"goal": 5, "interruption": 9})
    assert (result.start, result.end, result.description) == (165, 177.15, "Gol de RBB")
    assert _trim_goal_finish(clip, frames, {"goal": None, "interruption": 9}) == clip


def test_center_transition_rejects_a_transient_line():
    from football_highlights.detector import _center_transition_offset

    field = bytes([80]) * (320 * 180)
    center = bytearray(field)
    center[159::320] = bytes([200]) * 180
    assert _center_transition_offset(field + bytes(center) + field * 4) is None
    assert _center_transition_offset(field * 3 + bytes(center) * 4) == 0.3


def test_center_cut_preserves_goal_outcome_without_reinstating_an_early_pause():
    from football_highlights.detector import _apply_center_cut
    from football_highlights.models import Clip

    original = Clip(start=408, end=422.5, event_type="goal", importance=5,
                    description="Gol de PAR", first_goal_timestamp=421)
    reviewed = original.model_copy(update={"end": 421.65})
    assert _apply_center_cut(original, reviewed, 422.8).end == 422.4
    early_pause = reviewed.model_copy(update={"end": 421.4})
    assert _apply_center_cut(original, early_pause, 422.8) == early_pause
