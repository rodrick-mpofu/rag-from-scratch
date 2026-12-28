import json

import pytest

from rag.evaluation.dataset import EvalQuestion, load_questions


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "id": "q001",
        "question": "What is a natural parameter?",
        "expected_source": "cs229-notes1.pdf",
        "expected_contains": ["natural parameter"],
        "category": "definition",
    }
    record.update(overrides)
    return record


def test_load_questions_from_jsonl(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(_record(notes="Initial question.")) + "\n",
        encoding="utf-8",
    )

    assert load_questions(path) == [
        EvalQuestion(
            id="q001",
            question="What is a natural parameter?",
            expected_source="cs229-notes1.pdf",
            expected_contains=["natural parameter"],
            category="definition",
            notes="Initial question.",
        )
    ]


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [
                _record(),
                {key: value for key, value in _record().items() if key != "question"},
            ],
            "line 2: missing required field",
        ),
        (
            [_record(), _record()],
            "line 2: duplicate id 'q001'",
        ),
    ],
)
def test_load_questions_reports_invalid_line(tmp_path, records, message):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        load_questions(path)


def test_load_questions_rejects_invalid_phrase_count(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps(_record(expected_contains=[])),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="'expected_contains' must contain 1 to 3",
    ):
        load_questions(path)
