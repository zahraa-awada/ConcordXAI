
from concordxai.recording import WorkflowRecorder


def test_recording_starts_and_stops():
    recorder = WorkflowRecorder()

    recorder.start()
    assert recorder.is_recording

    recorder.stop()
    assert not recorder.is_recording


def test_records_operations_in_order():
    recorder = WorkflowRecorder()

    recorder.start()
    recorder.record("load", model_path="model.pkl")
    recorder.record("run", methods=["shap", "lime"])
    recorder.stop()

    events = recorder.get_events()

    assert len(events) == 2
    assert events[0]["action"] == "load"
    assert events[1]["action"] == "run"


def test_does_not_record_when_stopped():
    recorder = WorkflowRecorder()

    recorder.record("load", model_path="model.pkl")

    assert recorder.get_events() == []


def test_start_clears_previous_recording():
    recorder = WorkflowRecorder()

    recorder.start()
    recorder.record("load")
    recorder.stop()

    recorder.start()

    assert recorder.get_events() == []


def test_clear_removes_all_events():
    recorder = WorkflowRecorder()

    recorder.start()
    recorder.record("load")
    recorder.clear()

    assert recorder.get_events() == []
    assert not recorder.is_recording


def test_get_events_returns_a_copy():
    recorder = WorkflowRecorder()

    recorder.start()
    recorder.record("load", model_path="model.pkl")

    events = recorder.get_events()
    events.clear()

    assert len(recorder.get_events()) == 1
