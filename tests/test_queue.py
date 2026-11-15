"""The queue order and the assignment rules `all` and `prefix:N`."""
import pandas as pd
import pytest

from drosomark.config import load_config
from drosomark.protocol.queue import (
    QUEUE_FILE,
    assigned_clip_keys,
    assigned_from_config,
    prefix_length,
    read_queue,
)

# Queue order deliberately differs from both the row order in the file and the sorted key order,
# so a reader that used either would return a different list.
ORDERED = ["kq", "ka", "kz", "km", "kb"]


def write_queue(tmp_path, keys=ORDERED, order=None, rows=None):
    order = list(range(1, len(keys) + 1)) if order is None else order
    df = pd.DataFrame({"order": order, "clip_key": keys})
    if rows is not None:
        df = df.iloc[rows]
    p = tmp_path / QUEUE_FILE
    df.to_csv(p, index=False)
    return p


def test_the_queue_order_is_the_order_column_not_the_row_or_key_order(tmp_path):
    p = write_queue(tmp_path, rows=[3, 0, 4, 2, 1])
    assert pd.read_csv(p)["clip_key"].tolist() != ORDERED, "premise: rows are shuffled"
    assert sorted(ORDERED) != ORDERED, "premise: key order is not queue order"
    assert read_queue(p, ORDERED) == ORDERED


def test_the_order_values_need_not_be_contiguous(tmp_path):
    p = write_queue(tmp_path, order=[10, 20, 30, 40, 50], rows=[4, 3, 2, 1, 0])
    assert read_queue(p, ORDERED) == ORDERED


def test_a_missing_queue_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no clip queue"):
        read_queue(tmp_path / QUEUE_FILE, ORDERED)


@pytest.mark.parametrize("col", ["order", "clip_key"])
def test_a_missing_column_is_refused(tmp_path, col):
    p = write_queue(tmp_path)
    pd.read_csv(p).drop(columns=[col]).to_csv(p, index=False)
    with pytest.raises(ValueError, match=f"no \\['{col}'\\] column"):
        read_queue(p, ORDERED)


def test_an_order_that_is_not_a_whole_number_is_refused(tmp_path):
    p = write_queue(tmp_path, order=[1, 2, "2.5", 4, 5])
    with pytest.raises(ValueError, match="not a whole number"):
        read_queue(p, ORDERED)


def test_a_repeated_order_value_is_refused(tmp_path):
    """A tie would leave the order of those rows to the file's row order."""
    p = write_queue(tmp_path, order=[1, 2, 2, 4, 5])
    with pytest.raises(ValueError, match="appears more than once"):
        read_queue(p, ORDERED)


def test_a_key_listed_twice_is_refused(tmp_path):
    p = write_queue(tmp_path, keys=["ka", "kb", "ka"])
    with pytest.raises(ValueError, match="more than once"):
        read_queue(p, ORDERED)


def test_a_blank_key_is_refused(tmp_path):
    p = tmp_path / QUEUE_FILE
    p.write_text("order,clip_key\n1,ka\n2,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank clip_key"):
        read_queue(p, ORDERED)


def test_a_key_with_whitespace_around_it_is_refused(tmp_path):
    p = tmp_path / QUEUE_FILE
    p.write_text("order,clip_key\n1,ka\n2,kb \n", encoding="utf-8")
    with pytest.raises(ValueError, match="whitespace"):
        read_queue(p, ORDERED)


def test_a_queue_that_names_other_clips_than_the_set_is_refused(tmp_path):
    p = write_queue(tmp_path)
    assert read_queue(p, known_keys=set(ORDERED)) == ORDERED
    with pytest.raises(ValueError, match="name different clips"):
        read_queue(p, known_keys=set(ORDERED[:-1]))
    with pytest.raises(ValueError, match="name different clips"):
        read_queue(p, known_keys=[*ORDERED, "extra"])


def test_rule_all_gives_everyone_the_whole_queue():
    for who in ("a1", "a2", "anyone"):
        assert assigned_clip_keys(ORDERED, who, "all", "a1") == ORDERED
    assert assigned_clip_keys(ORDERED, "a2", "all", None) == ORDERED


def test_prefix_gives_the_first_n_rows_in_queue_order_and_the_coverage_annotator_all():
    got = assigned_clip_keys(ORDERED, "a2", "prefix:2", "a1")
    assert got == ["kq", "ka"], "the first 2 rows of the queue, in queue order"
    assert got != sorted(ORDERED)[:2]
    assert assigned_clip_keys(ORDERED, "a1", "prefix:2", "a1") == ORDERED


def test_a_prefix_longer_than_the_queue_is_the_whole_queue():
    assert assigned_clip_keys(ORDERED, "a2", "prefix:99", "a1") == ORDERED


def test_prefix_without_a_coverage_annotator_is_refused():
    with pytest.raises(ValueError, match="coverage annotator"):
        assigned_clip_keys(ORDERED, "a2", "prefix:2", None)


@pytest.mark.parametrize("rule", ["prefix:0", "prefix:", "prefix:-1", "prefix:2x", "first:2", ""])
def test_an_unknown_rule_is_refused(rule):
    with pytest.raises(ValueError, match="'all' or 'prefix:N'"):
        prefix_length(rule)


def test_a_blank_annotator_is_refused():
    with pytest.raises(ValueError, match="blank"):
        assigned_clip_keys(ORDERED, "  ", "all")


def test_the_configured_rule_is_applied_to_the_queue_file(tmp_path):
    p = write_queue(tmp_path, rows=[2, 4, 0, 1, 3])
    cfg_file = tmp_path / "project.yaml"
    cfg_file.write_text("assignment: {rule: 'prefix:3', coverage_annotator: a1}\n",
                        encoding="utf-8")
    cfg = load_config(cfg_file)
    assert assigned_from_config(cfg, p, "a2", ORDERED) == ORDERED[:3]
    assert assigned_from_config(cfg, p, "a1", ORDERED) == ORDERED


def test_the_clip_set_is_required(tmp_path):
    p = write_queue(tmp_path)
    with pytest.raises(TypeError):
        read_queue(p)
    with pytest.raises(TypeError, match="clip set"):
        read_queue(p, None)


def test_a_queue_key_with_no_clip_is_refused_and_named(tmp_path):
    p = write_queue(tmp_path)
    with pytest.raises(ValueError, match="1 only in the queue.*e.g. kb has no clip"):
        read_queue(p, ORDERED[:-1])


@pytest.mark.parametrize("key, why", [("a:b", "Windows"), (".k", "dot"), ("k\\1", "separator")])
def test_a_queue_key_that_cannot_name_a_file_is_refused(tmp_path, key, why):
    p = tmp_path / QUEUE_FILE
    p.write_text(f"order,clip_key\n1,ka\n2,{key}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"row 3: .*{why}"):
        read_queue(p, ["ka", key])
