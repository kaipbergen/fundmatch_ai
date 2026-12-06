"""Small text-normalization helpers shared across the pipeline."""


def normalize_whitespace(text: str) -> str:
    """
    Collapse any run of whitespace (spaces, tabs, newlines) down to a
    single space and strip the ends.

    EU fund descriptions in src/1_build_index.py are written as indented
    triple-quoted strings for readability, which embeds the literal
    newline + indentation of the source file (e.g. "\\n        ") into the
    text itself. That's harmless for sentence embeddings, which mostly
    ignore whitespace, but the same text is also served verbatim via
    GET /funds and used as `fund_description`/`fund_text` in match
    responses, where the raw indentation runs would be visible to users.
    """
    return " ".join(text.split())
