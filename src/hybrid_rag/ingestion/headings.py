"""Remembering which headings a section sits under."""


class HeadingTrail:
    """Tracks the current heading and its parents, such as "Guide > Plugins > Hishel"."""

    def __init__(self) -> None:
        self.title: str | None = None  # the nearest heading
        self._open: list[tuple[int, str]] = []  # (level, title), outermost first

    def enter(self, level: int, title: str | None) -> None:
        # A new heading closes every heading at its own level or deeper.
        self._open = [(depth, name) for depth, name in self._open if depth < level]
        if title:
            self._open.append((level, title))
        self.title = title

    @property
    def path(self) -> str | None:
        return " > ".join(name for _, name in self._open) or None
