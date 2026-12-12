"""Contract tests for Slice C: SPEC.md and the self-contained web demo.

The demo must make zero external requests, so the web files may not contain
any http:// or https:// reference at all (not even namespace strings).
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
WEB_FILES = [WEB / "index.html", WEB / "thought.css", WEB / "thought.js"]
HONEST_LABEL = "Simulation mirroring the protocol rules — programmatic agents, no LLM"
KINDS = ["hypothesis", "evidence", "endorsement", "challenge", "retraction"]


def read(path):
    return path.read_text(encoding="utf-8")


class TestFilesExist(unittest.TestCase):
    def test_spec_exists(self):
        self.assertTrue((ROOT / "SPEC.md").is_file())

    def test_web_files_exist(self):
        for path in WEB_FILES:
            with self.subTest(path=path.name):
                self.assertTrue(path.is_file(), f"missing {path}")

    def test_web_files_nonempty(self):
        for path in WEB_FILES:
            with self.subTest(path=path.name):
                self.assertGreater(len(read(path).strip()), 200)


class TestNoExternalResources(unittest.TestCase):
    def test_no_http_references_anywhere_in_web(self):
        for path in WEB_FILES:
            text = read(path)
            with self.subTest(path=path.name):
                self.assertNotIn("http://", text)
                self.assertNotIn("https://", text)
                self.assertNotIn("//cdn", text)

    def test_no_external_resource_tags(self):
        html = read(WEB / "index.html")
        # Local stylesheet/script only; no remote fonts, images, or frames.
        self.assertIn('href="thought.css"', html)
        self.assertIn('src="thought.js"', html)
        for forbidden in ("<img", "<iframe", "@import", "url("):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, html)
                self.assertNotIn(forbidden, read(WEB / "thought.css"))

    def test_favicon_is_inline_data_uri(self):
        html = read(WEB / "index.html")
        self.assertIn('rel="icon" href="data:image/svg+xml,', html)


class TestHonestLabelling(unittest.TestCase):
    def test_honest_label_present(self):
        self.assertIn(HONEST_LABEL, read(WEB / "index.html"))

    def test_kind_labels_present_in_words(self):
        html = read(WEB / "index.html").lower()
        js = read(WEB / "thought.js").lower()
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.assertIn(kind, html)
                self.assertIn(kind, js)

    def test_loading_state_present(self):
        html = read(WEB / "index.html")
        self.assertIn('id="loading"', html)
        self.assertIn("Loading simulation", html)

    def test_scenario_toggle_and_controls_present(self):
        html = read(WEB / "index.html")
        for marker in ('value="standard"', 'value="poisoned"',
                       'id="btn-step"', 'id="btn-play"', 'id="btn-reset"'):
            with self.subTest(marker=marker):
                self.assertIn(marker, html)

    def test_reduced_motion_respected(self):
        self.assertIn("prefers-reduced-motion", read(WEB / "thought.css"))
        self.assertIn("prefers-reduced-motion", read(WEB / "thought.js"))

    def test_status_not_colour_alone(self):
        js = read(WEB / "thought.js")
        # Leading/consensus state is spelled out in words, with percentages.
        self.assertIn("leading", js)
        self.assertIn("Consensus reached", js)
        self.assertIn("RETRACTED", js)
        self.assertIn("STALE", js)


class TestSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = read(ROOT / "SPEC.md")

    def test_not_an_ietf_document(self):
        self.assertIn("not an IETF document", self.spec)

    def test_key_sections_present(self):
        for heading in (
            "## Abstract",
            "## 2. Terminology",
            "## 5. Message types",
            "## 6. Confidence algebra",
            "## 7. Retraction propagation",
            "## 8. Subscription",
            "## 9. Consensus",
            "## 10. Worked example",
            "## 11. Honest limits",
            "## 12. Security considerations",
        ):
            with self.subTest(heading=heading):
                self.assertIn(heading, self.spec)

    def test_all_message_types_specified(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                self.assertIn(kind, self.spec.lower())

    def test_field_table_matches_thought_dataclass(self):
        for field in ("`id`", "`author`", "`kind`", "`claim`", "`confidence`",
                      "`parents`", "`target`", "`tick`", "`note`"):
            with self.subTest(field=field):
                self.assertIn(field, self.spec)

    def test_confidence_algebra_documented(self):
        for term in ("logit", "sigmoid", "log-odds", "0.5", "neutral",
                     "challenge_discount", "endorse_boost", "combine"):
            with self.subTest(term=term):
                self.assertIn(term, self.spec)

    def test_security_topics_covered(self):
        lowered = self.spec.lower()
        for topic in ("thought spam", "confidence inflation", "sybil",
                      "retraction abuse", "echo chamber"):
            with self.subTest(topic=topic):
                self.assertIn(topic, lowered)

    def test_honest_limits_stated(self):
        lowered = self.spec.lower()
        for phrase in ("programmatic agents, no llm", "toy problem",
                       "not calibrated", "no transport"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, lowered)


if __name__ == "__main__":
    unittest.main()
