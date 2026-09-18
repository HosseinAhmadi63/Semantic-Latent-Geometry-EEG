from slg_eeg.events import (
    EventRecord,
    normalize_description,
    parse_event_description,
    semantic_events,
    try_parse_event,
)


def test_normalize_description_removes_export_artifacts() -> None:
    assert normalize_description("\ufeff 0, Perception_image_flower_c###noise ") == (
        "Perception_image_flower_c"
    )


def test_parse_all_published_event_families() -> None:
    cases = {
        "Perception_image_flower_c": ("perception", "pictorial", "flower", "c"),
        "Imagination_image_guitar_m": ("imagination", "pictorial", "guitar", "m"),
        "Perception_t_penguin_2": ("perception", "orthographic", "penguin", "2"),
        "Imagination_t_flower_4": ("imagination", "orthographic", "flower", "4"),
        "Perceptiona_guitar_normal_": ("perception", "audio", "guitar", "normal"),
        "Imagination_a_penguin_high_": ("imagination", "audio", "penguin", "high"),
        "Perceptionaudio_a_guitar_normal_": (
            "perception",
            "audio",
            "guitar",
            "normal",
        ),
        "Imagination_audio_a_guitar_normal_": (
            "imagination",
            "audio",
            "guitar",
            "normal",
        ),
    }
    for description, expected in cases.items():
        event = parse_event_description(description, sample=128, onset_seconds=1.0)
        assert (event.phase, event.modality, event.concept, event.variant) == expected
        assert event.sample == 128
        assert event.onset_seconds == 1.0


def test_pairing_assigns_one_trial_to_perception_and_imagination() -> None:
    records = [
        EventRecord(10, 1.0, "Perceptiona_flower_normal_"),
        EventRecord(20, 2.0, "Imagination_a_flower_normal_"),
        EventRecord(30, 3.0, "Perception_image_guitar_c"),
        EventRecord(40, 4.0, "Imagination_image_guitar_c"),
    ]
    events = semantic_events(records, "3_3")
    assert events[0].trial_id == events[1].trial_id == "3_3-trial-0001"
    assert events[2].trial_id == events[3].trial_id == "3_3-trial-0002"
    assert len({event.trial_id for event in events}) == 2


def test_irrelevant_annotation_is_ignored() -> None:
    assert try_parse_event("boundary") is None
