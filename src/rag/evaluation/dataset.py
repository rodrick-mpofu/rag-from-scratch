import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

QuestionCategory = Literal[
    "definition",
    "exact-term",
    "paraphrase",
    "conceptual",
    "multi-hop",
]

_CATEGORIES = {
    "definition",
    "exact-term",
    "paraphrase",
    "conceptual",
    "multi-hop",
}


@dataclass(slots=True, frozen=True)
class EvalQuestion:
    id: str
    question: str
    expected_source: str
    expected_contains: list[str]
    category: QuestionCategory
    notes: str | None = None


def _invalid_question(line_number: int, message: str) -> ValueError:
    return ValueError(f"Invalid evaluation question at line {line_number}: {message}")


def _required_string(
    question: dict[str, object],
    field: str,
    line_number: int,
) -> str:
    value = question.get(field)

    if not isinstance(value, str) or not value.strip():
        raise _invalid_question(
            line_number,
            f"'{field}' must be a non-empty string",
        )

    return value


def load_questions(path: str | Path) -> list[EvalQuestion]:
    """Load and validate evaluation questions from a JSONL file."""
    questions: list[EvalQuestion] = []
    seen_ids: set[str] = set()

    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise _invalid_question(
                    line_number,
                    f"invalid JSON: {error.msg}",
                ) from error

            if not isinstance(record, dict):
                raise _invalid_question(
                    line_number,
                    "each line must contain a JSON object",
                )

            missing_fields = {
                "id",
                "question",
                "expected_source",
                "expected_contains",
                "category",
            } - record.keys()
            if missing_fields:
                fields = ", ".join(sorted(missing_fields))
                raise _invalid_question(
                    line_number,
                    f"missing required field(s): {fields}",
                )

            question_id = _required_string(record, "id", line_number)
            if question_id in seen_ids:
                raise _invalid_question(
                    line_number,
                    f"duplicate id '{question_id}'",
                )

            question_text = _required_string(
                record,
                "question",
                line_number,
            )
            expected_source = _required_string(
                record,
                "expected_source",
                line_number,
            )
            category = _required_string(record, "category", line_number)
            if category not in _CATEGORIES:
                allowed = ", ".join(sorted(_CATEGORIES))
                raise _invalid_question(
                    line_number,
                    f"'category' must be one of: {allowed}",
                )

            expected_contains = record["expected_contains"]
            if (
                not isinstance(expected_contains, list)
                or not 1 <= len(expected_contains) <= 3
                or any(
                    not isinstance(phrase, str) or not phrase.strip()
                    for phrase in expected_contains
                )
            ):
                raise _invalid_question(
                    line_number,
                    "'expected_contains' must contain 1 to 3 non-empty strings",
                )

            notes = record.get("notes")
            if notes is not None and not isinstance(notes, str):
                raise _invalid_question(
                    line_number,
                    "'notes' must be a string when provided",
                )

            questions.append(
                EvalQuestion(
                    id=question_id,
                    question=question_text,
                    expected_source=expected_source,
                    expected_contains=expected_contains,
                    category=cast(QuestionCategory, category),
                    notes=notes,
                )
            )
            seen_ids.add(question_id)

    return questions
