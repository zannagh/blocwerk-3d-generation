"""A scan that cannot be placed safely. Wrong positions cost more than a missing scan, so the stage stops."""


class PlacementRefused(RuntimeError):
    def __init__(self, reasons: list[str], numbers: dict):
        super().__init__("scan not placed on the wall: " + "; ".join(reasons))
        self.reasons, self.numbers = reasons, numbers


def require(checks: list[tuple[bool, str]], numbers: dict):
    """Raises with every failed check's text."""
    failed = [text for ok, text in checks if not ok]
    if failed:
        raise PlacementRefused(failed, numbers)
