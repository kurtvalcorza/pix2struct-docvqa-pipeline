"""The question header on the real VQA processor path: rendered in Pillow's bundled font (never the Hub's
Arial download) for adaptation batches and single-question inference, and actually drawn onto the page.
The processor and tokenizer come from the committed snapshot config; the inference check also needs the
pinned weights staged and is skipped otherwise."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pix2struct_docvqa_pipeline import (  # noqa: E402  -- after the importorskip guards
    DEFAULT_WEIGHTS_DIR,
    Pix2StructDocVQAPipeline,
    header_font_bytes,
)
from pix2struct_docvqa_pipeline.pipeline import WEIGHT_FILE  # noqa: E402


def _processor():
    from transformers import Pix2StructProcessor

    processor = Pix2StructProcessor.from_pretrained(str(DEFAULT_WEIGHTS_DIR), local_files_only=True)
    processor.image_processor.max_patches = 64
    return processor


def _page() -> Image.Image:
    image = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 20), "INVOICE 1234", fill="black")
    draw.text((20, 60), "Total: 56.70", fill="black")
    return image


@pytest.fixture
def font_calls(monkeypatch):
    """Record every header render and refuse the processor's Hub font fallback."""
    import huggingface_hub
    from transformers.models.pix2struct import image_processing_pil_pix2struct, image_processing_pix2struct

    calls = []

    def refuse(*args, **kwargs):
        raise AssertionError("the processor tried to download a font from the Hub")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    monkeypatch.setattr(huggingface_hub.HfApi, "hf_hub_download", refuse)
    for module in (image_processing_pix2struct, image_processing_pil_pix2struct):
        original = module.render_text

        def spy(text, *args, _original=original, **kwargs):
            calls.append((text, kwargs.get("font_bytes"), kwargs.get("font_path")))
            return _original(text, *args, **kwargs)

        monkeypatch.setattr(module, "render_text", spy)
    return calls


def test_adaptation_batches_render_each_question_in_the_bundled_font(font_calls):
    pipe = Pix2StructDocVQAPipeline(
        lambda *args: {"answer": "", "new_tokens": 0},
        _model=torch.nn.Linear(1, 1),
        _processor=_processor(),
        _font_bytes=header_font_bytes(),
    )
    records = [
        {"image": _page(), "question": "What is the total?"},
        {"image": _page(), "question": "Invoice no?"},
    ]
    inputs = pipe._training_inputs(records)
    assert inputs["flattened_patches"].shape[0] == 2 and inputs["attention_mask"].shape[0] == 2
    assert [call[1] == header_font_bytes() and call[2] is None for call in font_calls] == [True, True]
    assert [call[0] for call in font_calls] == ["What is the total?", "Invoice no?"]


def test_the_header_is_drawn_onto_the_page(font_calls):
    from pix2struct_docvqa_pipeline.pipeline import encode_vqa_inputs

    image_processor = _processor().image_processor
    image, font = _page(), header_font_bytes()
    first = encode_vqa_inputs(image_processor, [image], ["What is the total?"], font)
    second = encode_vqa_inputs(image_processor, [image], ["Invoice no?"], font)
    bare = image_processor(image, is_vqa=False, return_tensors="pt")
    assert first["flattened_patches"].shape == bare["flattened_patches"].shape
    assert not torch.equal(first["flattened_patches"], second["flattened_patches"])
    assert not torch.equal(first["flattened_patches"], bare["flattened_patches"])
    assert image_processor.is_vqa  # the shared processor's VQA flag is left as loaded


@pytest.mark.skipif(not (DEFAULT_WEIGHTS_DIR / WEIGHT_FILE).is_file(), reason="pinned snapshot not staged")
def test_inference_renders_the_question_in_the_bundled_font(font_calls):
    pipe = Pix2StructDocVQAPipeline.from_pretrained(device="cpu")
    out = pipe.answer(_page(), "What is the total?", max_new_tokens=4)
    assert isinstance(out["answer"], str)
    assert font_calls == [("What is the total?", header_font_bytes(), None)]
