from types import SimpleNamespace as NS

from sortie.core.config import CategoryNode
from sortie.core.content_classifier.candidates import candidates
from sortie.core.content_classifier.image import image_candidates

TREE = NS(children={
    "Images": NS(children={
        "d": NS(name="deserts", prompts=["desert"]),
        "m": NS(name="memes", prompts=["meme", "joke"]),
    }),
    "Documents": NS(children={
        "r": NS(name="reports", prompts=["report"]),
    }),
})


def test_returns_name_and_prompts_for_the_requested_branch():
    assert candidates(TREE, "Images") == [("deserts", ["desert"]), ("memes", ["meme", "joke"])]
    assert candidates(TREE, "Documents") == [("reports", ["report"])]


def test_missing_branch_returns_empty_list():
    assert candidates(TREE, "Videos") == []


def test_branch_with_no_children_returns_empty_list():
    tree = NS(children={"Images": NS(children={})})
    assert candidates(tree, "Images") == []


def test_nodes_without_prompts_are_skipped():
    tree = NS(children={"Images": NS(children={
        "container": NS(name="container", prompts=[]),
        "real": NS(name="real", prompts=["a thing"]),
    })})
    assert candidates(tree, "Images") == [("real", ["a thing"])]


def test_image_candidates_wrapper_matches_candidates():
    assert image_candidates(TREE) == candidates(TREE, "Images")


def test_real_tree_has_document_candidates():
    tree = CategoryNode.load_category_tree()
    names = [name for name, _ in candidates(tree, "Documents")]
    assert names == ["resume", "invoice", "legal"]