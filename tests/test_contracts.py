import pytest

from neurawave import labels, messages


def test_every_recording_label_maps_to_a_class_or_is_pending():
    for label, cls in labels.RECORDING_LABELS.items():
        assert cls is None or cls in labels.CLASSES, label
    assert labels.to_class("fall_seated") == "fall"
    assert labels.to_class("sit_still") is None
    assert labels.is_occupied("sit_still") and not labels.is_occupied("empty")
    with pytest.raises(ValueError):
        labels.to_class("jumping")


def test_topics_round_trip():
    name = messages.topic("lab", "A", "state")
    assert name == "nw/lab/A/state"
    assert messages.parse_topic(name) == ("lab", "A", "state")
    with pytest.raises(ValueError):
        messages.topic("lab", "A/B", "state")
    with pytest.raises(ValueError):
        messages.parse_topic("nw/lab/A/video")


def test_builders_produce_valid_messages():
    s = messages.state("A", occupancy="occupied", activity="walk_stand", confidence=0.9,
                       since=100.0, model_id="rf-test", gateway_id="gw-test", ts=105.0)
    e = messages.event("A", "visit_ended", {"start": 100.0, "end": 160.0, "duration_s": 60.0})
    h = messages.health("A", gateway_id="gw-test", receiver_online=True, packet_rate=100,
                        loss_ratio=0.0, rssi=-54, channel=1, crc_errors=0, last_frame_ts=104.9)
    for kind, msg in (("state", s), ("event", e), ("health", h)):
        messages.validate(kind, messages.decode(messages.encode(msg)))


@pytest.mark.parametrize("kind,change", [
    ("state", {"occupancy": "busy"}),
    ("state", {"activity": "dancing"}),
    ("state", {"confidence": 1.5}),
    ("state", {"v": 2}),
    ("event", {"type": "fire"}),
    ("event", {"data": {"from": "vacant"}}),
    ("health", {"receiver_online": 1}),
    ("health", {"packet_rate": True}),
])
def test_validate_rejects_broken_messages(kind, change):
    good = {
        "state": messages.state("A", occupancy="vacant", activity="empty", confidence=0.8,
                                since=1.0, model_id="m", gateway_id="g", ts=2.0),
        "event": messages.event("A", "occupancy_changed", {"from": "vacant", "to": "occupied"}),
        "health": messages.health("A", gateway_id="g", receiver_online=False, packet_rate=0,
                                  loss_ratio=0, rssi=None, channel=None, crc_errors=0,
                                  last_frame_ts=None),
    }[kind]
    with pytest.raises(ValueError):
        messages.validate(kind, {**good, **change})
