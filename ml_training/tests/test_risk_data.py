import pytest
from risk_data import LABELS, leave_one_company_out, load_examples

HEADER = "id,company,document,page,heading,text,label,label_source,labeler_notes\n"


def write(tmp_path, *rows):
    path = tmp_path / "risks.csv"
    path.write_text(HEADER + "\n".join(rows), encoding="utf-8-sig")
    return path


def test_rows_without_a_label_are_left_out(tmp_path):
    path = write(tmp_path, "a-1,A,a.pdf,1,,Loans are high,financial,human,", "a-2,A,a.pdf,2,,Share price may fall,,claude,")
    (example,) = load_examples(path)
    assert (example.id, example.label, example.checked_by_human) == ("a-1", "financial", True)


def test_misspelled_label_is_refused(tmp_path):
    with pytest.raises(ValueError, match="finacial"):
        load_examples(write(tmp_path, "a-1,A,a.pdf,1,,Loans are high,finacial,claude,"))


def test_a_company_is_never_on_both_sides(tmp_path):
    rows = [f"{c}-{i},{c},x.pdf,1,,text {i},{LABELS[i]},claude," for c in "ABC" for i in range(3)]
    folds = list(leave_one_company_out(load_examples(write(tmp_path, *rows))))
    assert [company for company, _, _ in folds] == ["A", "B", "C"]
    for company, train, test in folds:
        assert {e.company for e in test} == {company}
        assert company not in {e.company for e in train}
        assert len(train) + len(test) == 9
