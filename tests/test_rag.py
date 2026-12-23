import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main


ROOT = Path(__file__).resolve().parents[1]


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.testset = json.loads((ROOT / "tests" / "testset.json").read_text())

    def test_long_chapter_retrieves_a_bounded_relevant_context(self):
        chunks = []
        for page_number, text in enumerate(self.testset["chapter"], 1):
            chunks.extend(
                [
                    {"page": page_number, "text": text, "embedding": [0.0, 1.0, 0.0]},
                    {"page": page_number, "text": text + " Extra detail.", "embedding": [0.0, 1.0, 0.0]},
                ]
            )

        def fake_embed(texts):
            return np.array([[1.0, 0.0, 0.0] for _ in texts])

        chunks[-2]["embedding"] = [1.0, 0.0, 0.0]
        with patch.object(main, "embed", side_effect=fake_embed):
            selected, _ = main.retrieve(chunks, "How does the auditory nerve work?")

        self.assertEqual(len(chunks), 24)
        self.assertEqual(len(selected), main.RETRIEVAL_LIMIT)
        self.assertEqual(selected[0]["page"], 12)

    def test_below_threshold_does_not_send_context_to_gemini(self):
        chunks = [{"page": 1, "text": "chapter", "embedding": [1.0, 0.0]}]
        with patch.object(main, "load", return_value=chunks), \
             patch.object(main, "embed", return_value=np.array([[0.0, 1.0]])), \
             patch.object(main, "llm") as llm:
            result = main.chat(main.Chat(topicId="0123456789ab", question="unrelated"))

        self.assertEqual(result, {"answer": main.NOT_FOUND, "image": None, "sources": []})
        llm.assert_not_called()

    def test_source_chips_are_limited_to_cited_retrieved_pages(self):
        chunks = [
            {"page": 2, "text": "one", "embedding": [1.0, 0.0]},
            {"page": 5, "text": "two", "embedding": [1.0, 0.0]},
        ]
        with patch.object(main, "load", return_value=chunks), \
             patch.object(main, "embed", return_value=np.array([[1.0, 0.0]])), \
             patch.object(main, "llm", return_value="The chapter says this. (p. 5) (p. 99)"), \
             patch.object(main, "pick_image", return_value=None):
            result = main.chat(main.Chat(topicId="0123456789ab", question="question"))

        self.assertEqual(result["sources"], [5])

    def test_llm_refusal_has_no_page_chip_or_image(self):
        chunks = [{"page": 2, "text": "chapter", "embedding": [1.0, 0.0]}]
        with patch.object(main, "load", return_value=chunks), \
             patch.object(main, "embed", return_value=np.array([[1.0, 0.0]])), \
             patch.object(main, "llm", return_value=main.NOT_FOUND), \
             patch.object(main, "pick_image") as pick_image:
            result = main.chat(main.Chat(topicId="0123456789ab", question="question"))

        self.assertEqual(result, {"answer": main.NOT_FOUND, "image": None, "sources": []})
        pick_image.assert_not_called()

    def test_keyword_matching_requires_whole_terms_from_question(self):
        with patch.object(main, "embed", side_effect=lambda texts: np.ones((len(texts), 2))):
            self.assertIsNone(main.pick_image("Why does the guitar vibrate?"))
            self.assertIsNone(main.pick_image("Is the belly ringing?"))
            self.assertIsNone(main.pick_image("Is it early?"))
            self.assertEqual(main.pick_image("What makes the bell vibrate?")["filename"], "bell.png")

    def test_repeated_headers_are_removed_and_layout_mode_is_used(self):
        pages = [
            "SOUND AND VIBRATIONS\nLeft column text\nRight column text\nPage 1",
            "SOUND AND VIBRATIONS\nSecond page text\nMore content\nPage 2",
        ]
        self.assertEqual(
            main.remove_repeated_marginals(pages),
            ["Left column text\nRight column text", "Second page text\nMore content"],
        )

        class FakePage:
            def extract_text(self, *, extraction_mode):
                self.mode = extraction_mode
                return "Left column\nRight column"

        class FakeReader:
            pages = [FakePage()]

        reader = FakeReader()
        self.assertEqual(main.extract_pages(reader), ["Left column\nRight column"])
        self.assertEqual(reader.pages[0].mode, "layout")

    def test_two_column_text_is_read_down_the_left_then_right_column(self):
        layout = "\n".join([
            "First left-column line               First right-column line",
            "Second left-column line              Second right-column line",
            "Third left-column line               Third right-column line",
        ])
        result = main.columns_in_reading_order(layout)
        self.assertLess(result.index("Third left-column line"), result.index("First right-column line"))
        self.assertLess(result.index("First right-column line"), result.index("Third right-column line"))

    def test_retrieval_testset_expected_pages(self):
        words = sorted({
            word.casefold()
            for text in self.testset["chapter"]
            for word in re.findall(r"\b[a-z]+\b", text)
        } | {
            word.casefold()
            for case in self.testset["questions"]
            for word in re.findall(r"\b[a-z]+\b", case["question"])
        })
        ignored = {"a", "and", "are", "as", "does", "how", "is", "the", "to", "what", "when", "why"}

        def lexical_embed(texts):
            vectors = []
            for text in texts:
                tokens = {
                    word.casefold()
                    for word in re.findall(r"\b[a-z]+\b", text)
                    if word.casefold() not in ignored and word.casefold() not in {"sound", "vibrations"}
                }
                vector = np.array([float(word in tokens) for word in words])
                norm = np.linalg.norm(vector)
                vectors.append(vector / norm if norm else vector)
            return np.array(vectors)

        chunks = main.chunk(self.testset["chapter"])
        for chunk, vector in zip(
            chunks, lexical_embed([chunk["text"] for chunk in chunks])
        ):
            chunk["embedding"] = vector
        with patch.object(main, "embed", side_effect=lexical_embed):
            for case in self.testset["questions"]:
                selected, _ = main.retrieve(chunks, case["question"])
                if case["expected_page"] is None:
                    self.assertEqual(selected, [], case["question"])
                else:
                    self.assertIn(case["expected_page"], {chunk["page"] for chunk in selected})


if __name__ == "__main__":
    unittest.main()
