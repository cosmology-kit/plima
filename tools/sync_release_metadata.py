"""Synchronize release metadata before tagging a new version."""

import argparse
import re
from pathlib import Path


def sync_release_metadata(version: str) -> None:
    """Update the software version in citation metadata."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Expected a version in X.Y.Z format.")

    root = Path(__file__).resolve().parents[1]

    citation = root / "CITATION.cff"
    readme = root / "README.md"

    citation_text = citation.read_text(encoding="utf-8")
    readme_text = readme.read_text(encoding="utf-8")

    citation_text, n_cff = re.subn(
        r"(?m)^version:.*$",
        f'version: "{version}"',
        citation_text,
    )

    citation_text, n_schema = re.subn(
        r"(?m)^cff-version:.*$",
        "cff-version: 1.2.0",
        citation_text,
    )

    readme_text, n_readme = re.subn(
        r"(?m)^(\s*version\s*=\s*)\{[^}]+\}",
        rf"\g<1>{{{version}}}",
        readme_text,
    )

    if (n_cff, n_schema, n_readme) != (1, 1, 1):
        raise ValueError("Unexpected release metadata format.")

    citation.write_text(citation_text, encoding="utf-8")
    readme.write_text(readme_text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    args = parser.parse_args()

    sync_release_metadata(args.version)
