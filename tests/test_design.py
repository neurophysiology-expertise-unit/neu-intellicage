"""Design-file reader/editor checks against real .experiment files when they are on disk.

The files are animal-identifying controller data, so they are never committed; point
NEU_INTELLICAGE_DESIGNS at a folder of .experiment files to run these tests.
"""
import os
from pathlib import Path

import pytest

from neu_intellicage.design import Design, card

FOLDER = Path(os.environ.get("NEU_INTELLICAGE_DESIGNS",
                             "/mnt/sysfs01/users/cagatay/external/verstreken/intellicage/Experiments"))
FILES = sorted(FOLDER.glob("*.experiment")) if FOLDER.is_dir() else []
pytestmark = pytest.mark.skipif(not FILES, reason="no .experiment files available")


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_unedited_save_is_byte_identical(path, tmp_path):
    out = Design(path).save(tmp_path / "copy.experiment")
    assert Path(out).read_bytes() == path.read_bytes()


def test_edits_read_back(tmp_path):
    place = next((p for p in FILES if "Place Learning" in p.name and "already" not in p.name), None)
    if place is None:
        pytest.skip("no place-learning template")
    d = Design(place)
    d.rename("edited")
    d.timer_ms("DoorTime", 5000)
    d.cluster("Corner 1", corners="-+--", link="Corner 2")
    d.clear_actions("Hold")
    out = d.save(tmp_path / "edited.experiment")
    text = card(str(out))
    assert "name: 'edited'" in text
    assert "'period': 5000" in text
    assert "Corner 1       corners -+--  sides --++----  -> link Corner 2" in text
    assert "Hold         days=forever then -> Hold   []" in text
    # every other cluster keeps its own name after the shared-string move
    for name in ("Corner 2", "Corner 3", "Corner 4"):
        assert f"  {name:<14} corners" in text
