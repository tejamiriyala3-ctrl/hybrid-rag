"""Text tidying shared by all readers."""

import re


def decode_text(data: bytes) -> str:
    """Turn raw bytes into text: UTF-8 first, then the common Windows encoding."""
    try:
        return data.decode("utf-8-sig")  # "-sig" also removes a byte-order mark
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def clean_text(text: str) -> str:
    """Tidy whitespace without touching indentation, which matters inside code."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\xa0", " ")
    # Invisible control characters (PDF bullet symbols often turn into these).
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")
