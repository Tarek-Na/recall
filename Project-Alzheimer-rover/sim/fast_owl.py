"""OWLv2 through OpenVINO on the CPU: about 6 s a photo here instead of 14 s.

The image half is exported once at full precision; search words are scored
separately, so adding words costs almost nothing. The export is compared with
the original model before it is used and refused if it differs: half precision
on this laptop's graphics chip changed the boxes.
"""
from pathlib import Path

import numpy as np

SIZE = 960


def _load(folder):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    model = AutoModelForZeroShotObjectDetection.from_pretrained(folder, local_files_only=True, attn_implementation="eager")
    return model.eval(), AutoProcessor.from_pretrained(folder, local_files_only=True)


def export(folder, path):
    import openvino as ov
    import torch

    model, _ = _load(folder)

    class Eye(torch.nn.Module):
        def __init__(self, owl):
            super().__init__()
            self.owl = owl

        def forward(self, pixel_values):
            grid = self.owl.image_embedder(pixel_values=pixel_values)[0]
            batch, high, wide, depth = grid.shape
            patches = grid.reshape(batch, high * wide, depth)
            head = self.owl.class_head
            embedding = head.dense0(patches)
            embedding = embedding / (embedding.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
            return (embedding, head.logit_shift(patches), head.elu(head.logit_scale(patches)) + 1,
                    self.owl.box_predictor(patches, grid))

    eye = Eye(model).eval()
    sample = torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        original = [value.numpy() for value in eye(sample)]
        converted = ov.convert_model(eye, example_input=sample)
    converted.reshape({0: [1, 3, SIZE, SIZE]})
    partial = path.with_name("partial.xml")
    ov.save_model(converted, partial, compress_to_fp16=False)
    exported = _compile(partial)(sample.numpy())
    worst = max(float(np.abs(exported[i] - original[i]).max()) for i in range(4))
    if worst > 0.01:
        raise RuntimeError(f"the exported model differs from the original by {worst:.3f}; not using it")
    del exported
    partial.with_suffix(".bin").replace(path.with_suffix(".bin"))
    partial.replace(path)


def _compile(path):
    import openvino as ov

    return ov.Core().compile_model(str(path), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})


class FastOwl:
    """``words`` maps an item label to (search words, score it must reach)."""

    def __init__(self, folder, words, cache):
        import torch

        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / "owlv2_image.xml"
        if not path.exists():
            export(folder, path)
        model, self.processor = _load(folder)
        phrases = [phrase for phrase, _ in words.values()]
        tokens = self.processor(text=[phrases], return_tensors="pt")
        with torch.no_grad():
            pooled = model.owlv2.text_model(input_ids=tokens["input_ids"],
                                            attention_mask=tokens["attention_mask"]).pooler_output
            query = model.owlv2.text_projection(pooled).numpy()
        self.query = query / np.linalg.norm(query, axis=-1, keepdims=True)
        self.labels = tuple(words)
        self.cutoff = np.array([score for _, score in words.values()])
        self.network = _compile(path)

    def look(self, image_bgr):
        """[{label, score, box}] with boxes in image pixels; one label per box, duplicates removed."""
        height, width = image_bgr.shape[:2]
        pixels = self.processor(images=image_bgr[:, :, ::-1].copy(), return_tensors="pt")["pixel_values"].numpy()
        output = self.network(pixels)
        embedding, shift, scale, boxes = (output[i][0] for i in range(4))
        scores = 1 / (1 + np.exp(-(embedding @ self.query.T + shift) * scale))
        label = scores.argmax(1)
        best = scores.max(1)
        side = max(width, height)  # OWLv2 pads the photo to a square
        x, y, w, h = (boxes * side).T
        corners = np.clip(np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1), 0, [width, height] * 2)
        kept = []
        for index in np.argsort(-best):
            if best[index] >= self.cutoff[label[index]] and all(_overlap(corners[index], corners[k]) < 0.5 for k in kept):
                kept.append(index)
        return [{"label": self.labels[label[k]], "score": float(best[k]), "box": corners[k].tolist()} for k in kept]


def _overlap(a, b):
    wide = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    high = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = wide * high
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared + 1e-9)
