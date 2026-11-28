"""Hand-marking and proposal-review tools for multichannel Drosophila song recordings."""

from importlib.metadata import PackageNotFoundError, version


def _version() -> str:
    """The installed version; in a source tree that is not installed, the one in pyproject.toml."""
    try:
        return version("drosomark")
    except PackageNotFoundError:
        import tomllib
        from pathlib import Path

        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        try:
            return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return "0+unknown"


__version__ = _version()
