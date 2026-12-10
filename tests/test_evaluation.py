from src.evaluation.evaluate import prf, table_cell_accuracy, text_scores


def test_prf():
    conf = {("S", "S"): 3, ("S", "U"): 1, ("U", "U"): 4, ("U", "S"): 1, ("U", "AMBIGUOUS"): 1}
    s = prf(conf, "S")
    assert (s["precision"], s["recall"], s["support"]) == (0.75, 0.75, 4)
    assert prf(conf, "U")["recall"] == round(4 / 6, 4)


def test_table_cell_accuracy():
    truth = [["a", "b"], ["1", "2"]]
    assert table_cell_accuracy([["a", "b"], ["1", "2"]], truth) == 1.0
    assert table_cell_accuracy([["a", "x"], ["1"]], truth) == 0.5


def test_text_scores():
    s = text_scores("Hello, world!", "hello world again")
    assert s["token_recall"] == 2 / 3 and s["token_precision"] == 1.0
