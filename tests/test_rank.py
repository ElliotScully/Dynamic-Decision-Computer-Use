"""Candidate ranker logic (CPU only)."""

from ddcu.data import rank


def test_bm25_ranks_the_element_matching_the_task_first():
    docs = [
        rank.element_doc("div", "Sign in to your account"),
        rank.element_doc("input_text", "", {"placeholder": "From", "class": "originCity"}),
        rank.element_doc("button", "", {"aria_label": "Search flights", "id": "searchButton"}),
        rank.element_doc("a", "Hotels"),
    ]
    ranker = rank.BM25Ranker()
    assert rank.rank(ranker, "Search for flights from Boston", [], docs)[0] == 2
    # camelCase attribute values are split, so "origin city" finds the input.
    assert rank.rank(ranker, "Enter the origin city", [], docs)[0] == 1
    # Page order breaks ties; history joins the query.
    assert rank.rank(ranker, "nothing matches", [], docs) == [0, 1, 2, 3]
    assert rank.rank(ranker, "Book a trip", ["[link] Hotels -> CLICK"], docs)[0] == 3
    assert rank.rank(ranker, "anything", [], []) == []
