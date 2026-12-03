from eval.make_report import END, START, splice


def test_splice_replaces_only_between_markers() -> None:
    text = f"intro\n{START}\nold table\n{END}\noutro\n"
    assert splice(text, "new table") == f"intro\n{START}\nnew table\n{END}\noutro\n"


def test_splice_without_markers_leaves_text_alone() -> None:
    assert splice("no markers here", "new table") == "no markers here"
    assert splice(f"only {START} start", "new table") == f"only {START} start"
