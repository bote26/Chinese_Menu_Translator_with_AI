"""Headless smoke test of the Streamlit widgets, using Streamlit's own AppTest.

Two slice runs: the landing picker and the taste sidebar. Both stop before any
model call, so they need no API key and finish in well under a second.

The full-page run that used to live here drove the offline OCR path end to end.
With one reader that call costs money and a network round trip per test, so the
page itself is exercised by `python -m streamlit run streamlit_app.py` instead.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # streamlit missing or too old for the testing API
    AppTest = None  # type: ignore[assignment]

# Only the sidebar picker and the landing gallery - no model call, so this
# reproduces the widget-state wiring in well under a second.
PICKER_SCRIPT = f"""
import sys
sys.path.insert(0, {str(PROJECT_DIR)!r})
import streamlit as st
import streamlit_app as app
app._image_choice()
app._landing()
"""

# The taste sidebar on its own: widget seeding, saving, and the memory footer.
# MENU_DATA_DIR is set by the test, so this never touches the real profile.
TABLE_SCRIPT = f"""
import sys
sys.path.insert(0, {str(PROJECT_DIR)!r})
import streamlit as st
import streamlit_app as app
app._table_sidebar()
"""


@unittest.skipUnless(AppTest is not None, "streamlit is not installed")
class LandingPickerTests(unittest.TestCase):
    """The gallery buttons drive the sidebar selectbox through session state."""

    def setUp(self) -> None:
        # Imported here, not at module level: streamlit_app calls st.html at
        # import time, which only makes sense inside a script run.
        from streamlit_app import SAMPLES

        self.samples = [name for name in SAMPLES if (PROJECT_DIR / name).exists()]
        self.at = AppTest.from_string(PICKER_SCRIPT, default_timeout=120)
        self.at.run()
        self.assertFalse(self.at.exception)

    def test_landing_starts_with_no_sample_selected(self):
        self.assertEqual(self.at.selectbox[0].value, "(none)")
        self.assertEqual(
            [button.label for button in self.at.button], ["Scan this"] * len(self.samples)
        )

    def test_gallery_button_selects_that_sample(self):
        """Regression: writing the widget key from the page body raised
        StreamlitAPIException ("cannot be modified after the widget with key
        `sample_choice` is instantiated"). It must go through a callback."""
        self.at.button[2].click().run()
        self.assertFalse(self.at.exception, [exc.message for exc in self.at.exception])
        expected = self.samples[2]
        self.assertEqual(self.at.session_state["sample_choice"], expected)
        self.assertEqual(self.at.selectbox[0].value, expected)

    def test_every_gallery_button_works(self):
        for index, name in enumerate(self.samples):
            self.at.button[index].click().run()
            self.assertFalse(self.at.exception, [exc.message for exc in self.at.exception])
            self.assertEqual(self.at.session_state["sample_choice"], name)


@unittest.skipUnless(AppTest is not None, "streamlit is not installed")
class TableSidebarTests(unittest.TestCase):
    """The taste sidebar: seeding from disk, saving back, and the memory footer."""

    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self._previous = os.environ.get("MENU_DATA_DIR")
        os.environ["MENU_DATA_DIR"] = self.dir
        self.at = AppTest.from_string(TABLE_SCRIPT, default_timeout=60)
        self.at.run()
        self.assertFalse(self.at.exception, [e.message for e in self.at.exception])

    def tearDown(self) -> None:
        if self._previous is None:
            os.environ.pop("MENU_DATA_DIR", None)
        else:
            os.environ["MENU_DATA_DIR"] = self._previous

    def test_asks_for_the_four_things_the_user_knows(self):
        labels = [box.label for box in self.at.number_input]
        self.assertEqual(labels, ["How many people?", "Total budget (CNY, 0 = no limit)"])
        self.assertEqual(len(self.at.multiselect), 1)   # allergens
        self.assertEqual(len(self.at.checkbox), 2)      # learn spice, vegetarian only
        self.assertTrue(any("Anything else" in box.label for box in self.at.text_area))

    def test_defaults_come_from_the_profile_on_disk(self):
        self.assertEqual(self.at.number_input[0].value, 2)

    def test_a_change_is_written_to_the_profile_file(self):
        self.at.number_input[0].set_value(5).run()
        self.assertFalse(self.at.exception, [e.message for e in self.at.exception])
        saved = json.loads((Path(self.dir) / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["party_size"], 5)

    def test_allergens_are_saved_as_a_tuple(self):
        self.at.multiselect[0].set_value(["peanut", "sesame"]).run()
        saved = json.loads((Path(self.dir) / "profile.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["avoid_allergens"], ["peanut", "sesame"])

    def test_memory_footer_says_nothing_is_learned_yet(self):
        self.assertTrue(
            any("Nothing learned yet" in caption.value for caption in self.at.caption)
        )


if __name__ == "__main__":
    unittest.main()
