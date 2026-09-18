from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

PHASES = ("perception", "imagination")
MODALITIES = ("audio", "orthographic", "pictorial")
CONCEPTS = ("flower", "guitar", "penguin")


@dataclass(frozen=True)
class EventRecord:
    sample: int
    onset_seconds: float
    description: str


@dataclass(frozen=True)
class SemanticEvent:
    sample: int
    onset_seconds: float
    description: str
    phase: str
    phase_label: int
    modality: str
    modality_label: int
    concept: str
    concept_label: int
    variant: str
    trial_id: str = ""

    @property
    def condition(self) -> str:
        return f"{self.phase}_{self.modality}_{self.concept}"

    @property
    def pairing_key(self) -> tuple[str, str, str]:
        return self.modality, self.concept, self.variant


def normalize_description(description: str) -> str:
    value = str(description).strip().lstrip("\ufeff")
    value = re.sub(r"^\s*0\s*,\s*", "", value)
    value = value.split("###", maxsplit=1)[0]
    return value.strip()


def parse_event_description(
    description: str, sample: int = 0, onset_seconds: float = 0.0
) -> SemanticEvent:
    normalized = normalize_description(description)
    phase_match = re.match(r"^(Perception|Imagination)(.*)$", normalized, flags=re.IGNORECASE)
    if phase_match is None:
        raise ValueError(f"Not a semantic perception/imagination event: {description}")
    phase = phase_match.group(1).lower()
    body = phase_match.group(2).strip().lstrip("_")
    lowered = body.lower()
    modality_patterns = (
        ("pictorial", "image_"),
        ("orthographic", "t_"),
        ("audio", "audio_a_"),
        ("audio", "a_"),
    )
    modality = ""
    payload = ""
    for candidate, prefix in modality_patterns:
        if lowered.startswith(prefix):
            modality = candidate
            payload = body[len(prefix) :]
            break
    if not modality:
        raise ValueError(f"Unrecognized semantic modality in event: {description}")
    tokens = [token for token in payload.strip("_").split("_") if token]
    if not tokens:
        raise ValueError(f"Missing semantic concept in event: {description}")
    concept = tokens[0].lower()
    if concept not in CONCEPTS:
        raise ValueError(f"Unrecognized semantic concept in event: {description}")
    variant = "_".join(token.lower() for token in tokens[1:])
    return SemanticEvent(
        sample=int(sample),
        onset_seconds=float(onset_seconds),
        description=normalized,
        phase=phase,
        phase_label=PHASES.index(phase),
        modality=modality,
        modality_label=MODALITIES.index(modality),
        concept=concept,
        concept_label=CONCEPTS.index(concept),
        variant=variant,
    )


def try_parse_event(
    description: str, sample: int = 0, onset_seconds: float = 0.0
) -> SemanticEvent | None:
    try:
        return parse_event_description(description, sample, onset_seconds)
    except ValueError:
        return None


def raw_annotation_events(raw: Any) -> list[EventRecord]:
    import mne

    events, event_ids = mne.events_from_annotations(raw, regexp=None, verbose=False)
    descriptions = {int(value): key for key, value in event_ids.items()}
    records = []
    sampling_rate = float(raw.info["sfreq"])
    for sample, _, event_code in events:
        relative_sample = int(sample - raw.first_samp)
        records.append(
            EventRecord(
                sample=relative_sample,
                onset_seconds=relative_sample / sampling_rate,
                description=normalize_description(descriptions[int(event_code)]),
            )
        )
    return sorted(records, key=lambda item: (item.sample, item.description))


def semantic_events(records: Iterable[EventRecord], recording_key: str = "recording") -> list[SemanticEvent]:
    parsed = []
    for record in sorted(records, key=lambda item: (item.sample, item.description)):
        event = try_parse_event(record.description, record.sample, record.onset_seconds)
        if event is not None:
            parsed.append(event)
    queues: dict[tuple[str, str, str], deque[str]] = defaultdict(deque)
    result = []
    next_trial = 1
    for event in parsed:
        if event.phase == "perception":
            trial_id = f"{recording_key}-trial-{next_trial:04d}"
            next_trial += 1
            queues[event.pairing_key].append(trial_id)
        elif queues[event.pairing_key]:
            trial_id = queues[event.pairing_key].popleft()
        else:
            trial_id = f"{recording_key}-trial-{next_trial:04d}"
            next_trial += 1
        result.append(replace(event, trial_id=trial_id))
    return result


def events_from_raw(raw: Any, recording_key: str = "recording") -> list[SemanticEvent]:
    return semantic_events(raw_annotation_events(raw), recording_key)


def condition_counts(events: Iterable[SemanticEvent]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        counts[event.condition] = counts.get(event.condition, 0) + 1
    return dict(sorted(counts.items()))


__all__ = [
    "CONCEPTS",
    "MODALITIES",
    "PHASES",
    "EventRecord",
    "SemanticEvent",
    "condition_counts",
    "events_from_raw",
    "normalize_description",
    "parse_event_description",
    "raw_annotation_events",
    "semantic_events",
    "try_parse_event",
]
