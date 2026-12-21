from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROFILES = sorted((ROOT / "src" / "csx_tools" / "profiles").glob("*.py"))


@pytest.mark.parametrize("profile", PROFILES, ids=lambda path: path.stem)
def test_profile_has_docs_page(profile: Path):
    page = ROOT / "docs" / "profiles" / f"{profile.stem.replace('_', '-')}.md"
    assert page.is_file(), f"Add a page for the {profile.stem} profile at {page}"
