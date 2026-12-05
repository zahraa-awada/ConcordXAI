
import pytest

from concordxai.script_export import generate_script, export_script


def sample_events():
    return [
        {
            "action": "load",
            "details": {
                "model_path": "model.pkl",
                "test_path": "test.csv",
                "target": "label",
                "train_path": None,
            },
        },
        {
            "action": "run",
            "details": {
                "methods": ["shap", "lime"],
                "n_seeds": 5,
                "n_background": 50,
                "n_explain": 25,
                "k": 5,
                "n_repeats": 10,
                "class_index": 1,
            },
        },
    ]


def test_generate_script_returns_python_code():
    script = generate_script(sample_events())

    assert isinstance(script, str)
    assert "def replay():" in script
    assert 'action == "load"' in script
    assert 'action == "run"' in script


def test_generated_script_is_valid_python():
    script = generate_script(sample_events())

    compile(script, "recorded_workflow.py", "exec")


def test_generated_script_contains_recorded_paths():
    script = generate_script(sample_events())

    assert "model.pkl" in script
    assert "test.csv" in script
    assert "label" in script


def test_export_script_creates_file(tmp_path):
    output_path = tmp_path / "recorded_workflow.py"

    result = export_script(sample_events(), output_path)

    assert result == output_path
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == generate_script(
        sample_events()
    )


def test_export_script_rejects_empty_events(tmp_path):
    output_path = tmp_path / "empty_workflow.py"

    with pytest.raises(ValueError):
        export_script([], output_path)

    assert not output_path.exists()
