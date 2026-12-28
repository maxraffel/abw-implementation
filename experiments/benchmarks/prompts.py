"""Read reusable prompt cases and preserve their source provenance."""

from hashlib import sha256
from pathlib import Path

from .bundle import read_json

LIBRARIES = Path(__file__).with_name("prompt_libraries")


def load_prompt_library(selection, *, vocabulary=None, token_budget=None):
    selection = str(selection)
    path = Path(selection)
    if path.name == selection and not path.suffix:
        path = LIBRARIES / f"{selection}.json"
    try:
        raw = path.read_bytes()
        library = read_json(raw)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load prompt library {selection!r}: {exc}") from exc

    if not isinstance(library, dict):
        raise TypeError(f"Prompt library {selection!r} must be a JSON object")
    records = library.get("cases")
    if library.get("generator") == "vocabulary-essays":
        if not vocabulary or token_budget is None or token_budget < 1:
            raise ValueError("Vocabulary essays require a vocabulary and positive token budget")
        words = (3 * token_budget + 3) // 4
        records = [
            {
                "id": f"attribute-{index}",
                "prompt": (
                    f"Write a varied, engaging essay of about {words} words about "
                    f"{attribute}. Use several detailed paragraphs and concrete examples."
                ),
                "targets": [attribute],
                "source": {"attribute": attribute},
            }
            for index, attribute in enumerate(vocabulary, start=1)
        ]
    if not isinstance(records, list) or not records:
        raise ValueError(f"Prompt library {selection!r} needs a nonempty cases list")

    cases = []
    seen = set()
    sources = {}
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise TypeError(f"Prompt case {index} in {selection!r} must be an object")
        case_id = record.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"Prompt case {index} in {selection!r} needs a nonempty string ID"
            )
        if case_id in seen:
            raise ValueError(f"Duplicate prompt case ID {case_id!r} in {selection!r}")
        seen.add(case_id)
        prompt = record.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                f"Prompt case {case_id!r} in {selection!r} needs nonempty text"
            )
        targets = record.get("targets", [])
        if not isinstance(targets, list) or any(
            not isinstance(label, str) or not label.strip() for label in targets
        ):
            raise ValueError(
                f"Targets for prompt case {case_id!r} must be a list of labels"
            )
        if len(targets) != len(set(targets)):
            raise ValueError(f"Duplicate target labels for prompt case {case_id!r}")
        cases.append({"id": case_id, "prompt": prompt, "targets": targets})
        if "source" in record:
            sources[case_id] = record["source"]
    provenance = {
        "name": path.stem,
        "sha256": sha256(raw).hexdigest(),
        "source": library.get("source"),
        "case_sources": sources,
    }
    if "generator" in library:
        provenance["generator"] = library["generator"]
    return cases, provenance
