import numpy as np
import pytest

from perception.detection.key_agreement import KeyAgreementDetector, agreement_scores


def test_joint_boxes_need_spatial_support_and_both_scores():
    boxes = [[0,0,2,2],[5,5,7,7]]
    actual = agreement_scores(boxes,[.81,.9],[[0,0,2,2],[0,0,1,1]],[.64,1])
    assert actual == pytest.approx([.72,0])
    assert not agreement_scores(boxes,[.81,.9],[],[]).any()
    assert not agreement_scores([],[],boxes,[.8,.6]).size


def test_invalid_evidence_is_refused():
    with pytest.raises(ValueError):
        agreement_scores([[0,0,1,1]], [np.nan], [], [])
    with pytest.raises(ValueError):
        agreement_scores([], [1], [], [])
    with pytest.raises(RuntimeError):
        KeyAgreementDetector("no-owl", "no-head").detect(None, "cam", 0.)
