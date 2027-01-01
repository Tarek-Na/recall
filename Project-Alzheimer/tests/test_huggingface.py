"""The real-detector adapters -- spec §3 stage 5, spec §11's substitution claim.

Split deliberately in two. The conversion logic is tested exhaustively and runs
anywhere: it is where the silent, plausible-looking errors live -- a channel
order that costs accuracy without raising, a box format that is wrong by half a
width. The model-backed tests run only where weights are already on disk, and
are skipped rather than failed elsewhere, so the suite stays runnable on a
machine that has never downloaded a model.
"""

from __future__ import annotations

import numpy as np
import pytest

from perception.detection import Detection, Detector
from perception.detection.huggingface import (
    BENCHMARK_PROMPTS,
    CALIBRATED_THRESHOLDS,
    COCO_ITEMS_OF_INTEREST,
    DEFAULT_OPEN_VOCABULARY_MODEL,
    DEFAULT_PROMPTS,
    ClosedVocabularyDetector,
    OpenVocabularyDetector,
    ReferenceCheckError,
    checkpoint_name,
    decode_detr_style,
    owl_target_size,
    to_pil,
)

YOLOS = "hustvl/yolos-tiny"
OWLVIT = "models/owlvit-base-patch32"
"""A local directory: these weights had to be fetched with curl, because the
hub client's Xet transfer stalls on this connection without ever erroring."""


def weights_present(model_name: str) -> bool:
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(model_name, local_files_only=True)
        return True
    except Exception:
        return False


def owlvit_present() -> bool:
    import os

    return os.path.isdir(OWLVIT) and os.path.exists(
        os.path.join(OWLVIT, "model.safetensors")
    )


needs_yolos = pytest.mark.skipif(
    not weights_present(YOLOS), reason=f"{YOLOS} weights not downloaded"
)
needs_owlvit = pytest.mark.skipif(
    not owlvit_present(), reason=f"{OWLVIT} weights not downloaded"
)

OWLV2 = "models/owlv2-base-patch16-ensemble"
OWLV2_BYTES = 619_918_824
"""The weights' exact size: a partly downloaded file must skip, not fail obscurely."""


def owlv2_present() -> bool:
    import os

    path = os.path.join(OWLV2, "model.safetensors")
    return os.path.exists(path) and os.path.getsize(path) == OWLV2_BYTES


needs_owlv2 = pytest.mark.skipif(not owlv2_present(), reason=f"{OWLV2} weights not downloaded")


class TestToPil:
    def test_bgr_becomes_rgb(self):
        # The error this catches produces no exception and no obviously wrong
        # output -- just a model fed blue where it expects red, and quietly
        # worse detections. Pure blue in the interface's BGR convention must
        # arrive at the model as pure blue.
        bgr = np.zeros((4, 4, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255
        assert to_pil(bgr).getpixel((0, 0)) == (0, 0, 255)

    def test_red_survives_the_round_trip_too(self):
        bgr = np.zeros((4, 4, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255
        assert to_pil(bgr).getpixel((0, 0)) == (255, 0, 0)

    def test_dimensions_are_preserved(self):
        image = to_pil(np.zeros((72, 128, 3), dtype=np.uint8))
        assert (image.width, image.height) == (128, 72)

    def test_float_images_are_accepted_and_clipped(self):
        frame = np.full((4, 4, 3), 300.0)
        assert to_pil(frame).getpixel((0, 0)) == (255, 255, 255)

    def test_a_greyscale_image_is_refused(self):
        with pytest.raises(ValueError, match="HxWx3"):
            to_pil(np.zeros((16, 16)))

    def test_an_rgba_image_is_refused(self):
        with pytest.raises(ValueError, match="HxWx3"):
            to_pil(np.zeros((16, 16, 4), dtype=np.uint8))


class TestDecodeDetrStyle:
    def _outputs(self, boxes_cxcywh, class_scores):
        """Minimal stand-in for a DETR model's output object."""
        torch = pytest.importorskip("torch")

        class Outputs:
            pass

        outputs = Outputs()
        outputs.logits = torch.log(torch.tensor([class_scores], dtype=torch.float32))
        outputs.pred_boxes = torch.tensor([boxes_cxcywh], dtype=torch.float32)
        return outputs

    def test_normalised_centre_boxes_become_absolute_corners(self):
        # DETR predicts cx, cy, w, h normalised to the image; the Detection
        # contract is absolute x1, y1, x2, y2. Getting this wrong is off by
        # half a box, which looks almost right and tracks almost right.
        outputs = self._outputs(
            [[0.5, 0.5, 0.25, 0.5]], [[0.9, 0.05, 0.05]]
        )
        boxes, scores, ids, queries = decode_detr_style(outputs, 800, 400, 0.3)
        assert np.allclose(boxes[0], [300.0, 100.0, 500.0, 300.0])
        assert scores[0] == pytest.approx(0.9, abs=1e-5)
        assert ids[0] == 0
        assert queries[0] == 0

    def test_the_no_object_class_is_never_returned(self):
        # The final logit is DETR's "nothing here" class. A decoder that treats
        # it as a category reports a detection for every empty query, which is
        # a hundred phantom objects per frame.
        outputs = self._outputs(
            [[0.5, 0.5, 0.2, 0.2]], [[0.01, 0.01, 0.98]]
        )
        boxes, scores, ids, queries = decode_detr_style(outputs, 800, 400, 0.3)
        assert len(boxes) == 0

    def test_low_scoring_queries_are_dropped(self):
        outputs = self._outputs(
            [[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]],
            [[0.9, 0.05, 0.05], [0.2, 0.1, 0.7]],
        )
        boxes, scores, ids, queries = decode_detr_style(outputs, 800, 400, 0.3)
        assert len(boxes) == 1
        assert queries[0] == 0

    def test_query_indices_point_back_at_the_right_rows(self):
        # The reason this function exists at all: the library's own
        # post-processing returns boxes and scores but discards which decoder
        # query produced each, and that index is what the appearance embedding
        # is looked up by.
        outputs = self._outputs(
            [[0.1, 0.1, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]],
            [[0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.7, 0.2, 0.1]],
        )
        boxes, scores, ids, queries = decode_detr_style(outputs, 100, 100, 0.3)
        assert list(queries) == [1, 2]

    def test_non_detr_outputs_are_declined_rather_than_guessed_at(self):
        class Outputs:
            pass

        assert decode_detr_style(Outputs(), 100, 100, 0.3) is None


class TestQueryStates:
    """Which rows of ``last_hidden_state`` belong to the detection queries.

    Added after an ONNX export exposed that YOLOS's hidden state has 1701 rows
    for 100 queries. The earlier tests checked that each detection carried a
    normalised embedding, which a patch token from the image's top-left corner
    satisfies perfectly well -- so they passed on wrong embeddings.
    """

    def _outputs(self, sequence_length, n_queries, width=4):
        torch = pytest.importorskip("torch")

        class Outputs:
            pass

        outputs = Outputs()
        outputs.logits = torch.zeros(1, n_queries, 3)
        # Each row holds its own index, so a test can see which rows came back.
        rows = torch.arange(sequence_length, dtype=torch.float32)[:, None]
        outputs.last_hidden_state = rows.repeat(1, width)[None]
        return outputs

    def test_yolos_queries_are_the_trailing_rows(self):
        from perception.detection.huggingface import _query_states

        states = _query_states(self._outputs(sequence_length=1701, n_queries=100))
        assert states.shape == (100, 4)
        # Query 0 is row 1601 -- after the class token and 1600 image patches.
        assert states[0, 0] == 1601
        assert states[-1, 0] == 1700

    def test_detr_state_is_already_one_row_per_query(self):
        from perception.detection.huggingface import _query_states

        states = _query_states(self._outputs(sequence_length=100, n_queries=100))
        assert states.shape == (100, 4)
        assert states[0, 0] == 0

    def test_a_state_shorter_than_the_query_count_is_refused(self):
        from perception.detection.huggingface import _query_states

        assert _query_states(self._outputs(sequence_length=50, n_queries=100)) is None


class TestOwlBoxScaling:
    """The target size handed to OWL post-processing.

    For OWLv2 the square is correct whether or not the library does the padding
    arithmetic itself; current transformers does, so this is defence rather than
    a fix (see ``owl_target_size``)."""

    def test_owlvit_boxes_are_fractions_of_the_frame(self):
        assert owl_target_size("owlvit", 1280, 720) == (720, 1280)

    def test_owlv2_boxes_are_fractions_of_the_padded_square(self):
        assert owl_target_size("owlv2", 1280, 720) == (1280, 1280)
        assert owl_target_size("owlv2", 480, 640) == (640, 640)

    def test_the_detector_reads_the_model_type_from_the_loaded_model(self):
        # No weights needed: a stand-in model and processor record what the
        # detector asks the post-processing for.
        torch = pytest.importorskip("torch")
        requested = {}

        class Processor:
            def __call__(self, text, images, return_tensors):
                return {"pixel_values": torch.zeros(1)}

            def post_process_grounded_object_detection(self, outputs, threshold, target_sizes):
                requested["target_sizes"] = target_sizes
                return [{"scores": torch.tensor([0.5]), "labels": torch.tensor([0]),
                         "boxes": torch.tensor([[10.0, 20.0, 30.0, 40.0]])}]

        class Model:
            class config:
                model_type = "owlv2"

            def __call__(self, **inputs):
                return object()

        detector = OpenVocabularyDetector(model_name="google/owlv2-base-patch16-ensemble")
        detector._model, detector._processor = Model(), Processor()
        found = detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8), "cam_sw", 0.0)
        assert requested["target_sizes"] == [(1280, 1280)]
        assert found[0].bbox_px.tolist() == [10.0, 20.0, 30.0, 40.0]


class TestConfiguration:
    def test_coco_has_no_class_for_the_objects_that_matter_most(self):
        # Not a limitation of this code -- a fact about COCO, and the reason
        # the open-vocabulary path exists. Worth a test so that the claim in
        # docs/DETECTOR_SELECTION.md cannot quietly rot.
        for missing in ("glasses", "keys", "wallet", "hearing_aid"):
            assert missing not in COCO_ITEMS_OF_INTEREST.values()

    def test_the_open_vocabulary_prompts_do_cover_them(self):
        for needed in ("glasses", "keys", "wallet", "remote", "phone"):
            assert needed in DEFAULT_PROMPTS.values()

    def test_hearing_aids_are_left_out_on_purpose(self):
        # 5-8 px from a corner camera: a prompt that can never fire reads as
        # "not seen" when the truth is "cannot be seen".
        assert "hearing_aid" not in DEFAULT_PROMPTS.values()

    def test_the_default_is_the_benchmarks_winner_with_its_prompts(self):
        detector = OpenVocabularyDetector()
        assert detector.model_name == DEFAULT_OPEN_VOCABULARY_MODEL == "google/owlv2-base-patch16-ensemble"
        assert detector.prompts == BENCHMARK_PROMPTS

    def test_each_default_item_gets_its_calibrated_threshold(self):
        thresholds = OpenVocabularyDetector().thresholds
        assert thresholds["eyeglasses"] == (0.29507, True)
        assert thresholds["keys"] == (0.4656, True)
        assert all(calibrated for _, calibrated in thresholds.values())

    def test_the_operating_point_selects_the_threshold_column(self):
        assert OpenVocabularyDetector(false_alarms_per_image=0.2).thresholds["eyeglasses"] == (0.19538, True)

    def test_an_unmeasured_operating_point_is_refused(self):
        with pytest.raises(ValueError, match="measured"):
            OpenVocabularyDetector(false_alarms_per_image=0.1)

    def test_a_reworded_prompt_loses_its_calibration(self):
        # The threshold was measured for "eyeglasses"; "a pair of eyeglasses"
        # scores differently and must not borrow it.
        detector = OpenVocabularyDetector(prompts={"a pair of eyeglasses": "glasses", "keys": "keys"})
        assert detector.thresholds["a pair of eyeglasses"] == (detector.score_threshold, False)
        assert detector.thresholds["keys"] == (0.4656, True)

    def test_another_model_is_never_given_owlv2s_thresholds(self):
        detector = OpenVocabularyDetector(model_name="google/owlvit-base-patch32")
        assert not any(calibrated for _, calibrated in detector.thresholds.values())

    def test_calibration_can_be_switched_off(self):
        detector = OpenVocabularyDetector(false_alarms_per_image=None, score_threshold=0.02)
        assert set(detector.thresholds.values()) == {(0.02, False)}

    def test_a_local_copy_of_the_weights_is_recognised_as_the_same_checkpoint(self):
        assert checkpoint_name("models/owlv2-base-patch16-ensemble") == "owlv2-base-patch16-ensemble"
        assert checkpoint_name("C:\\weights\\owlv2-base-patch16-ensemble\\") == "owlv2-base-patch16-ensemble"
        assert OpenVocabularyDetector(model_name="models/owlv2-base-patch16-ensemble").thresholds["keys"][1]

    def test_the_thresholds_are_the_benchmarks_measured_ones(self):
        import json
        import os

        path = os.path.join("results", "open_vocab_lvis.json")
        if not os.path.exists(path):
            pytest.skip("results/open_vocab_lvis.json not present")
        measured = json.load(open(path, encoding="utf-8"))["models"][DEFAULT_OPEN_VOCABULARY_MODEL]
        for label, (prompt, rates) in CALIBRATED_THRESHOLDS["owlv2-base-patch16-ensemble"].items():
            assert BENCHMARK_PROMPTS[prompt] == label
            for point in measured["categories"][label]["points"]:
                assert rates[point["fp_per_image"]] == pytest.approx(point["threshold"], abs=1e-5)

    def test_prompts_are_phrased_to_avoid_the_drinking_glass_collision(self):
        # "glasses" alone retrieves tumblers about as readily as spectacles.
        phrase = next(p for p, label in DEFAULT_PROMPTS.items() if label == "glasses")
        assert phrase != "glasses"
        assert "eyeglasses" in phrase or "spectacles" in phrase

    def test_labels_are_known_before_the_model_is_loaded(self):
        # Configuration should be inspectable without a few hundred megabytes
        # of weights, so a room can be set up offline.
        assert "phone" in ClosedVocabularyDetector().labels
        assert "glasses" in OpenVocabularyDetector().labels

    def test_detecting_before_loading_says_so_clearly(self):
        with pytest.raises(RuntimeError, match="not loaded"):
            ClosedVocabularyDetector().detect(
                np.zeros((8, 8, 3), dtype=np.uint8), "cam_sw", 0.0
            )

    def test_the_open_vocabulary_threshold_is_not_a_classifier_threshold(self):
        # OWL-ViT scores are image-text similarities, not probabilities, and
        # sit far lower. Carrying DETR's 0.3 across finds nothing, which looks
        # exactly like a broken install.
        assert OpenVocabularyDetector().score_threshold < 0.15


@pytest.fixture(scope="module")
def detector():
    """Loaded once for the module -- a few hundred milliseconds each time."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return ClosedVocabularyDetector(
        model_name=YOLOS, keep_unmapped=True, score_threshold=0.5,
        local_files_only=True,
    ).load()


@pytest.fixture(scope="module")
def photograph():
    """A real photograph, shipped with matplotlib, in the BGR convention.

    Real imagery matters here: a detector will happily report a full-frame
    television in random noise at 0.96 confidence, so synthetic input cannot
    tell a working adapter from a broken one.
    """
    import os

    matplotlib = pytest.importorskip("matplotlib")
    from PIL import Image

    path = os.path.join(
        os.path.dirname(matplotlib.__file__),
        "mpl-data", "sample_data", "grace_hopper.jpg",
    )
    return np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()


@needs_yolos
class TestAgainstRealWeights:
    def test_it_satisfies_the_detector_protocol(self, detector):
        # Spec §11: substitutable for the mock without changes above.
        assert isinstance(detector, Detector)

    def test_it_finds_the_person_in_a_real_photograph(self, detector, photograph):
        found = detector.detect(photograph, "cam_sw", 1_700_000_000.0)
        people = [d for d in found if d.label == "person"]
        assert people, f"found only {[d.label for d in found]}"
        assert people[0].score > 0.9

    def test_every_detection_satisfies_the_contract(self, detector, photograph):
        for detection in detector.detect(photograph, "cam_sw", 1_700_000_000.0):
            assert isinstance(detection, Detection)
            assert detection.camera_name == "cam_sw"
            assert detection.timestamp == 1_700_000_000.0
            assert 0.0 <= detection.score <= 1.0
            # __post_init__ rejects reversed boxes, so reaching here proves
            # x2>=x1 and y2>=y1; this pins the box to the image as well.
            x1, y1, x2, y2 = detection.bbox_px
            assert 0 <= x1 < x2 <= photograph.shape[1] + 1
            assert 0 <= y1 < y2 <= photograph.shape[0] + 1

    def test_detections_carry_an_appearance_embedding(self, detector, photograph):
        # Instance identity (spec §7) has nothing to work with otherwise. These
        # come from the decoder state of the query that produced each box.
        found = detector.detect(photograph, "cam_sw", 0.0)
        assert found
        assert all(d.embedding is not None for d in found)
        # Detection normalises embeddings on construction.
        assert all(
            np.isclose(np.linalg.norm(d.embedding), 1.0) for d in found
        )

    def test_each_embedding_is_its_own_querys_state(self, detector, photograph):
        # The check the earlier tests lacked: not merely that an embedding is
        # present, but that it is the hidden state of the query that produced
        # this particular box.
        torch = pytest.importorskip("torch")

        from perception.detection.huggingface import to_pil

        image = to_pil(photograph)
        inputs = detector._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = detector._model(**inputs)
        n_queries = outputs.logits.shape[1]
        states = outputs.last_hidden_state[0].numpy()[-n_queries:]

        found = detector.detect(photograph, "cam_sw", 0.0)
        assert found
        for detection in found:
            query = detection.metadata["query_index"]
            expected = states[query] / np.linalg.norm(states[query])
            assert np.allclose(detection.embedding, expected, atol=1e-4), (
                f"{detection.label}: embedding is not query {query}'s state"
            )

    def test_two_objects_get_different_embeddings(self, detector, photograph):
        found = detector.detect(photograph, "cam_sw", 0.0)
        labels = {d.label: d for d in found}
        if len(labels) < 2:
            pytest.skip("the photograph yielded only one class")
        first, second = list(labels.values())[:2]
        assert first.similarity(second) < 0.99

    def test_input_resolution_changes_what_is_found(self, detector, photograph):
        # The project's central detection finding, on a real model: shrinking
        # the input is not free. Whatever else changes, the tie -- the small
        # object in this photograph -- is the one at risk.
        detector.input_size_px = 800
        large = detector.detect(photograph, "cam_sw", 0.0)
        detector.input_size_px = 200
        small = detector.detect(photograph, "cam_sw", 0.0)
        detector.input_size_px = None
        assert len(large) >= len(small)

    def test_unmapped_classes_are_dropped_by_default(self, photograph):
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
        # A detector that also reports sofas and people would have the tracker
        # maintaining tracks for the furniture.
        strict = ClosedVocabularyDetector(
            model_name=YOLOS, score_threshold=0.5, local_files_only=True
        ).load()
        assert all(d.label in strict.labels for d in strict.detect(photograph, "c", 0.0))

    def test_tiling_a_real_model_keeps_the_contract(self, detector, photograph):
        from perception.detection.tiling import TiledDetector

        tiled = TiledDetector(inner=detector, tile_px=320, overlap_px=96)
        found = tiled.detect(photograph, "cam_sw", 0.0)
        for detection in found:
            x1, y1, x2, y2 = detection.bbox_px
            assert 0 <= x1 < x2 <= photograph.shape[1] + 1
            assert 0 <= y1 < y2 <= photograph.shape[0] + 1


@pytest.fixture(scope="module")
def owl():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    return OpenVocabularyDetector(
        model_name=OWLVIT, local_files_only=True,
        prompts={
            "a person": "person",
            "a necktie": "tie",
            "a pair of eyeglasses": "glasses",
        },
    ).load()


@needs_owlvit
class TestOpenVocabulary:
    """The path that reaches glasses, keys and wallets -- spec §1's actual list.

    A closed-vocabulary model cannot be tested on these at all, because COCO has
    no class for them. This is the only route, so it is worth checking that it
    genuinely works rather than merely loads.
    """

    def test_it_satisfies_the_detector_protocol(self, owl):
        assert isinstance(owl, Detector)

    def test_it_finds_eyeglasses_from_a_text_prompt_alone(self, owl, photograph):
        # The capability the whole open-vocabulary route exists for: no
        # training, no labelled data, no COCO class -- just the phrase. The
        # subject of this photograph wears browline spectacles.
        found = owl.detect(photograph, "cam_sw", 0.0)
        glasses = [d for d in found if d.label == "glasses"]
        assert glasses, f"found only {[d.label for d in found]}"

        # ...and in the right place: upper-middle of a portrait, on the face.
        x1, y1, x2, y2 = glasses[0].bbox_px
        height, width = photograph.shape[:2]
        assert 0.15 * height < (y1 + y2) / 2 < 0.55 * height
        assert 0.2 * width < (x1 + x2) / 2 < 0.8 * width

    def test_prompts_are_reported_under_the_project_label(self, owl, photograph):
        # The model is asked about "a pair of eyeglasses"; everything above
        # this layer only ever sees "glasses".
        for detection in owl.detect(photograph, "cam_sw", 0.0):
            assert detection.label in owl.labels
            assert detection.metadata["prompt"] in owl.prompts

    def test_scores_are_similarities_not_probabilities(self, owl, photograph):
        # OWL-ViT's scores sit far below a softmax classifier's. A correct
        # detection here scores around 0.25-0.4, which is why carrying DETR's
        # 0.3 threshold across would discard most true positives.
        found = owl.detect(photograph, "cam_sw", 0.0)
        assert found
        assert max(d.score for d in found) < 0.9

    def test_every_detection_satisfies_the_contract(self, owl, photograph):
        for detection in owl.detect(photograph, "cam_sw", 5.0):
            assert isinstance(detection, Detection)
            assert detection.timestamp == 5.0
            x1, y1, x2, y2 = detection.bbox_px
            assert 0 <= x1 < x2 <= photograph.shape[1] + 1
            assert 0 <= y1 < y2 <= photograph.shape[0] + 1

    def test_an_absent_object_is_not_invented(self, owl, photograph):
        # Open-vocabulary detectors will answer any prompt, so the guard that
        # matters is that a confidently-absent object stays absent.
        picky = OpenVocabularyDetector(
            model_name=OWLVIT, local_files_only=True,
            prompts={"a live giraffe": "giraffe"}, score_threshold=0.25,
        ).load()
        assert picky.detect(photograph, "cam_sw", 0.0) == []


@pytest.fixture(scope="module")
def owlv2():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from experiments.room_photos import LOW_SCORE, PROMPTS

    # Calibration off, so every detection the benchmark adapter reports is
    # comparable; the reference check still runs.
    return OpenVocabularyDetector(
        model_name=OWLV2, local_files_only=True, prompts=dict(PROMPTS),
        false_alarms_per_image=None, score_threshold=LOW_SCORE, nms_iou=None,
    ).load()


@needs_owlv2
class TestOwlv2ProductionPath:
    """OWLv2 B/16 through the class the robot runs, against the benchmark's adapter.

    The benchmark measured OWLv2 through its own adapter, whose boxes were
    checked against LVIS labels. The production detector is a different code
    path, and its thresholds are only valid if it produces the same scores and
    boxes. The photograph is a portrait, where OWLv2's padding makes the two
    axes scale differently from the frame's own proportions.
    """

    def test_it_reproduces_the_benchmark_adapters_detections(self, owlv2, photograph):
        from experiments.colab.open_vocab_lvis import OwlAdapter

        adapter = OwlAdapter(OWLV2, device="cpu")
        prompts = list(owlv2.prompts)
        expected = sorted(
            ((owlv2.prompts[prompts[index]], score, box) for index, score, box
             in adapter.detect(to_pil(photograph), prompts)),
            key=lambda row: -row[1],
        )
        found = sorted(owlv2.detect(photograph, "cam_sw", 0.0), key=lambda d: -d.score)
        assert len(found) == len(expected) > 0
        for detection, (label, score, box) in zip(found[:10], expected[:10]):
            assert detection.label == label
            assert detection.score == pytest.approx(score, abs=1e-4)
            assert np.allclose(detection.bbox_px, box, atol=0.5)

    def test_the_glasses_are_found_on_her_face(self, owlv2, photograph):
        glasses = [d for d in owlv2.detect(photograph, "cam_sw", 0.0) if d.label == "glasses"]
        assert glasses, "no glasses at all"
        best = max(glasses, key=lambda d: d.score)
        x1, y1, x2, y2 = best.bbox_px
        height, width = photograph.shape[:2]
        assert 0.15 * height < (y1 + y2) / 2 < 0.55 * height
        assert 0.2 * width < (x1 + x2) / 2 < 0.8 * width

    def test_it_passed_its_reference_check_on_loading(self, owlv2):
        check = owlv2.reference_check
        assert check is not None and check.passed, check
        assert check.iou > 0.95

    def test_a_box_decoder_regression_fails_the_reference_check(self, owlv2, monkeypatch):
        # The failure class the check exists for, as MM-Grounding DINO showed
        # under transformers 5.16.1: real scores, boxes in the wrong place.
        # Simulated by shifting every decoded box sideways by 60 px.
        genuine = owlv2._processor.post_process_grounded_object_detection

        def shifted(*args, **kwargs):
            results = genuine(*args, **kwargs)
            for result in results:
                result["boxes"] = result["boxes"] + torch.tensor([60.0, 0.0, 60.0, 0.0])
            return results

        torch = pytest.importorskip("torch")
        monkeypatch.setattr(owlv2._processor, "post_process_grounded_object_detection", shifted)
        check = owlv2.verify()
        assert not check.passed and check.score == pytest.approx(owlv2.reference_check.score)
        assert "Refusing to trust it" in check.detail


@needs_owlv2
class TestOwlv2Defaults:
    """The detector as the robot will construct it: no arguments but where the weights are."""

    @pytest.fixture(scope="class")
    def default(self):
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
        return OpenVocabularyDetector(model_name=OWLV2, local_files_only=True).load()

    def test_every_reported_detection_cleared_its_calibrated_threshold(self, default, photograph):
        for detection in default.detect(photograph, "cam_sw", 0.0):
            assert detection.metadata["calibrated"] is True
            assert detection.score >= detection.metadata["threshold"]

    def test_her_glasses_fall_just_short_of_the_strict_operating_point(self, default, photograph):
        # A plainly visible, worn pair scores 0.27 against a 0.295 threshold
        # for one false alarm per twenty images -- documented, not hidden.
        assert not [d for d in default.detect(photograph, "cam_sw", 0.0) if d.label == "glasses"]
        relaxed = OpenVocabularyDetector(model_name=OWLV2, local_files_only=True,
                                         false_alarms_per_image=0.2, verify_on_load=False)
        relaxed._model, relaxed._processor = default._model, default._processor
        assert [d for d in relaxed.detect(photograph, "cam_sw", 0.0) if d.label == "glasses"]


class TestReferenceCheckWithoutWeights:
    def test_a_failed_check_stops_the_detector_from_loading(self, monkeypatch):
        pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        import perception.detection.huggingface as module

        class Stub:
            config = type("config", (), {"model_type": "owlv2"})

            def eval(self):
                return self

            def to(self, device):
                return self

        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: object())
        monkeypatch.setattr(transformers.AutoModelForZeroShotObjectDetection, "from_pretrained",
                            lambda *a, **k: Stub())
        failing = module.ReferenceCheck(False, 0.3, 0.27, 0.266, "boxes in the wrong place")
        monkeypatch.setattr(OpenVocabularyDetector, "verify", lambda self: failing)
        with pytest.raises(ReferenceCheckError, match="wrong place"):
            OpenVocabularyDetector().load()

    def test_a_model_with_no_reference_loads_unchecked(self, monkeypatch):
        pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: object())
        stub = type("Stub", (), {"eval": lambda self: self, "to": lambda self, device: self})()
        monkeypatch.setattr(transformers.AutoModelForZeroShotObjectDetection, "from_pretrained",
                            lambda *a, **k: stub)
        detector = OpenVocabularyDetector(model_name="google/owlvit-base-patch32").load()
        assert detector.reference_check is None


class TestHalfPrecisionWithoutWeights:
    """FP16 ran OWLv2 3.6x faster on a T4 at the same recall; these check the wiring, not the GPU."""

    def test_half_precision_is_refused_where_it_cannot_help(self):
        with pytest.raises(ValueError, match="float16 needs a GPU"):
            OpenVocabularyDetector(device="cpu", precision="float16")
        with pytest.raises(ValueError, match="precision must be one of"):
            OpenVocabularyDetector(device="cuda", precision="int8")
        OpenVocabularyDetector(device="cuda", precision="float16")

    def test_the_model_is_converted_after_it_is_moved_to_the_gpu(self, monkeypatch):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")

        calls = []

        class Stub:
            def eval(self):
                return self

            def to(self, *args, **kwargs):
                calls.append((args, kwargs))
                return self

        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: object())
        monkeypatch.setattr(transformers.AutoModelForZeroShotObjectDetection, "from_pretrained", lambda *a, **k: Stub())
        OpenVocabularyDetector(device="cuda", precision="float16", verify_on_load=False).load()
        assert calls == [(("cuda",), {}), ((), {"dtype": torch.float16})]

    def test_pixels_go_in_at_half_precision_and_boxes_are_decoded_at_full(self):
        torch = pytest.importorskip("torch")

        seen = {}

        class Processor:
            def __call__(self, **kwargs):
                return {"pixel_values": torch.zeros(1, 3, 8, 8), "input_ids": torch.zeros(1, 4, dtype=torch.long)}

            def post_process_grounded_object_detection(self, outputs, **kwargs):
                seen["decoded"] = {key: value.dtype for key, value in outputs.items()}
                return [{"scores": [], "labels": [], "boxes": []}]

        class Model:
            config = type("config", (), {"model_type": "owlv2"})

            def __call__(self, **inputs):
                seen["pixels"] = inputs["pixel_values"].dtype
                seen["ids"] = inputs["input_ids"].dtype
                return {"logits": torch.zeros(1, 5, 1, dtype=torch.float16),
                        "pred_boxes": torch.zeros(1, 5, 4, dtype=torch.float16)}

        detector = OpenVocabularyDetector(device="cpu", verify_on_load=False)
        detector.precision = "float16"  # the CPU refusal is tested above; the casting is what is under test
        detector._model, detector._processor = Model(), Processor()
        assert detector.detect(np.zeros((8, 8, 3), np.uint8), "cam_sw", 0.0) == []
        assert seen["pixels"] == torch.float16 and seen["ids"] == torch.long
        assert seen["decoded"] == {"logits": torch.float32, "pred_boxes": torch.float32}
