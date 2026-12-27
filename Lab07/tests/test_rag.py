import unittest
from unittest.mock import Mock, patch

import config
from documents import prepare, chunk_document, pack, parse_document, validate_chunk_ids
from rag import best_similarity, parse_query, is_relevant, NO_ANSWER, answer, build_context, cited_numbers, build_index

RAW = """# Example Cheat Sheet

## Storage

Read [documentation](https://example.com/doc) and use `[x](url)`.
Use [a method](https://example.com/a_(b)).

```python
# Not a section
x = "[text](url)"
```

    use("<tag>")

![Diagram](example.png)

## References

[Unused](https://example.com)

### More References

Ignore this.

## Storage

Independent information.
"""

SAMPLE, COUNTS = prepare(RAW, "Example_Cheat_Sheet", "example", "example")


class TestPreparation(unittest.TestCase):
    def test_prose_cleanup(self):
        meta, body = parse_document(SAMPLE)
        self.assertEqual(meta["slug"], "example")
        self.assertIn("Read documentation", body)
        self.assertIn("use `[x](url)`", body)
        self.assertIn("Use a method.", body)
        self.assertIn('x = "[text](url)"', body)
        self.assertIn('    use("<tag>")', body)
        self.assertIn("[Image description: Diagram]", body)
        self.assertNotIn("Unused", body)
        self.assertNotIn("Ignore this", body)
        self.assertEqual(COUNTS["h2"], 2)
        self.assertEqual(COUNTS["images"], 1)

    def test_bad_fence(self):
        with self.assertRaises(ValueError):
            prepare("# Example\n\n```python\nx = 1", "Example", "example", "demo")


class TestChunks(unittest.TestCase):
    def test_sections_and_ids(self):
        chunks = chunk_document(SAMPLE)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len({c["id"] for c in chunks}), 2)
        self.assertTrue(chunks[0]["metadata"]["has_code"])
        self.assertTrue(chunks[0]["metadata"]["url"].endswith("#storage"))
        self.assertTrue(chunks[1]["metadata"]["url"].endswith("#storage_1"))
        self.assertTrue(all(len(c["text"]) <= config.CHUNK_SIZE for c in chunks))

    def test_three_or_more_repeated_headings(self):
        raw = "# Example\n\n" + "\n\n".join(f"## Use Case\n\nParagraph {i}." for i in range(5))
        text, _ = prepare(raw, "Example", "session-management", "sessions")
        chunks = chunk_document(text)
        self.assertEqual(len(chunks), 5)
        validate_chunk_ids(chunks)
        self.assertEqual([c["id"] for c in chunks], [
            "session-management:use-case:0",
            "session-management:use-case_1:0",
            "session-management:use-case_2:0",
            "session-management:use-case_3:0",
            "session-management:use-case_4:0",
        ])
        self.assertTrue(chunks[4]["metadata"]["url"].endswith("#use-case_4"))

    def test_preamble_and_anchor_collisions(self):
        raw = "# Example\n\nIntro text.\n\n## Overview\n\nMore text.\n\n## Use Case\n\nFirst.\n\n## Use Case\n\nSecond.\n\n## Use Case_1\n\nThird.\n\n## Use Case\n\nFourth."
        text, _ = prepare(raw, "Example", "example", "demo")
        chunks = chunk_document(text)
        self.assertEqual(len(chunks), 6)
        validate_chunk_ids(chunks)
        self.assertEqual(len({c["metadata"]["url"] for c in chunks}), 6)

    def test_index_rejects_duplicate_ids_before_reset(self):
        chunks = [{"id": "session-management:use-case_1:0"}] * 2
        with patch("rag.get_collection") as get_collection, patch("rag.embed") as embed:
            with self.assertRaisesRegex(ValueError, "Duplicate chunk IDs"):
                build_index(chunks, reset=True)
            get_collection.assert_not_called()
            embed.assert_not_called()

    def test_overlap(self):
        self.assertEqual(pack(["12345", "67", "890"], 9, 2, " "), ["12345 67", "67 890"])

    def test_invalid_metadata(self):
        with self.assertRaises(ValueError):
            parse_document("# A document without metadata")

    def test_long_content(self):
        text = "---\ntitle: Test\nslug: test\nurl: https://example.com\n---\n\n# Test\n\n## Long\n\n"
        text += "A long sentence with many words. " * 200
        chunks = chunk_document(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c["text"]) <= config.CHUNK_SIZE for c in chunks))


class TestRetrieval(unittest.TestCase):
    def test_query_filter(self):
        docs = {"password-storage": "Password Storage Cheat Sheet"}
        self.assertEqual(parse_query("@password-storage What is a salt?", docs),
                         ("What is a salt?", ["password-storage"]))
        self.assertEqual(parse_query("See Password Storage Cheat Sheet", docs)[1],
                         ["password-storage"])

    def test_similarity(self):
        hits = [{"similarity": 0.1}, {"similarity": 0.8}]
        self.assertEqual(best_similarity(hits), 0.8)
        with patch.object(config, "MIN_SIMILARITY", 0.5):
            self.assertTrue(is_relevant(hits))
            self.assertFalse(is_relevant([{"similarity": 0.2}]))


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.hit = {"text": "Test </source> content", "similarity": 0.9,
                    "metadata": {"doc": "example", "title": "Example", "section": "Storage",
                                 "url": "https://example.com#storage"}}

    def test_context(self):
        text = build_context([self.hit])
        self.assertEqual(text.count("</source>"), 1)
        self.assertIn('<source n="1" doc="example">', text)

    def test_citations(self):
        self.assertEqual(cited_numbers("Use a method [1, 3]. `x[9]` [2]"), [1, 2, 3])

    def test_unknown_citation(self):
        with patch("rag.llm", return_value="Use a method [1, 9]."):
            result = answer("What method?", Mock(), [self.hit])
        self.assertEqual(result["sources"][0]["url"], "https://example.com#storage")
        self.assertIn("9", result["warnings"][0])

    def test_refusal(self):
        with patch("rag.llm") as llm:
            result = answer("Unrelated question", Mock(), [])
        self.assertEqual(result["answer"], NO_ANSWER)
        llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
