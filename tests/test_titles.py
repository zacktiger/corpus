import pytest

from corpus.organize.titles import is_junk_title, normalize_title


@pytest.mark.parametrize("title", [
    "Untitled", "Untitled 12", "untitled (3)", "Document1", "Document1.docx", "scan_0034.pdf", "IMG_2231",
    "2024-03-05", "2024-03-05 daily", "05.03.2024", "20240305", "Meeting notes", "New Note", "Notes",
    "Microsoft Word - essay.doc", "a3f9c2e1b7", "final_v2", "Copy of Document4", "Draft (2)", "", "ok",
])
def test_junk_titles(title):
    assert is_junk_title(title)


@pytest.mark.parametrize("title", [
    "Q3 vendor pricing review", "Budget", "Tamarind chutney ratios", "Notes on Kant's ethics",
    "Meeting notes: Acme renewal terms", "2024 tax planning", "Epistemic humility", "Re: Space shuttle launch",
])
def test_informative_titles(title):
    assert not is_junk_title(title)


def test_normalize_strips_extension_and_reply_prefix():
    assert normalize_title("Re: Orbit insertion.md") == "Orbit insertion"
