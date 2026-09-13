import pytest

from task_driven_sr.evaluate import read_labels, summarize


def test_scores_abstentions_and_extra_characters_without_changing_denominator():
    metrics, rows = summarize(
        {"a": "AB123CD", "b": "1234AB56"},
        {"a": "AB1_3CD", "b": "1234AB56X"},
    )
    assert metrics["sequences"] == 2
    assert metrics["mean_wecr"] == 13.5
    assert metrics["character_accuracy_percent"] == pytest.approx(100 * 14 / 15)
    assert metrics["exact_match_percent"] == 0
    assert rows[1]["wrong_characters"] == 1


def test_missing_predictions_are_an_error_instead_of_a_smaller_evaluation():
    with pytest.raises(ValueError, match="Missing predictions.*b"):
        summarize({"a": "AB123CD", "b": "CD123AB"}, {"a": "AB123CD"})


def test_incomplete_label_row_cannot_be_scored_as_the_word_none(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("sequence_id,text\nseq_000\n")
    with pytest.raises(ValueError, match="Incomplete CSV row"):
        read_labels(labels, "sequence_id", "text")
