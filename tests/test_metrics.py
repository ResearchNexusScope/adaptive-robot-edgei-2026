from adaptive_robot.core.metrics import classification_report, roc_auc_score
from adaptive_robot.deploy.command_mapper import CommandMapper


def test_classification_report_matches_hand_computed_values():
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.1, 0.4, 0.6, 0.4, 0.8, 0.9]
    report = classification_report(y_true, y_prob, threshold=0.5)
    # predictions: 0,0,1,0,1,1 -> 4 correct out of 6
    assert abs(report["accuracy"] - 4 / 6) < 1e-9
    assert report["per_class"][0]["support"] == 3
    assert report["per_class"][1]["support"] == 3
    assert abs(report["auroc"] - roc_auc_score(y_true, y_prob)) < 1e-12
    assert 0.0 <= report["auroc"] <= 1.0


def test_command_mapper_implements_paper_eq_18():
    mapper = CommandMapper(0.4, 0.6)
    assert mapper.map(0.1) == "left"
    assert mapper.map(0.5) == "forward"
    assert mapper.map(0.9) == "right"
    assert -1.0 <= mapper.steering(0.2) <= 0.0
    assert mapper.steering(0.5) == 0.0
