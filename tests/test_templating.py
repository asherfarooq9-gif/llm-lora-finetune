import pytest

pytest.importorskip("tokenizers")

from lora_ft.data import Example  # noqa: E402
from lora_ft.errors import TemplateError  # noqa: E402
from lora_ft.templating import (  # noqa: E402
    encode_example,
    filter_by_tokens,
    render_full,
    render_prompt,
    to_prompt_completion,
)
from lora_ft.tiny import build_tiny_tokenizer  # noqa: E402

TEXTS = ["hello there general kenobi", "formal register sentence", "rewrite the sentence"]


@pytest.fixture(scope="module")
def tok():
    return build_tiny_tokenizer(TEXTS)


def test_prompt_completion_shape():
    rec = to_prompt_completion(Example("q", "a"), system="sys")
    assert [m["role"] for m in rec["prompt"]] == ["system", "user"]
    assert rec["completion"] == [{"role": "assistant", "content": "a"}]


def test_render_prompt_is_prefix_of_full(tok):
    ex = Example("rewrite the sentence", "hello there")
    prompt, full = render_prompt(tok, ex.instruction), render_full(tok, ex)
    assert prompt.endswith("<|assistant|>\n") and full.startswith(prompt)
    assert full.rstrip().endswith("</s>")


def test_labels_mask_prompt_and_cover_completion(tok):
    enc = encode_example(tok, Example("rewrite the sentence", "hello there"))
    assert len(enc.input_ids) == len(enc.labels)
    n_masked = sum(label == -100 for label in enc.labels)
    assert 0 < n_masked < len(enc.labels)
    assert all(label == -100 for label in enc.labels[:n_masked])
    assert enc.labels[n_masked:] == enc.input_ids[n_masked:]


def test_missing_chat_template_fails_closed(tok):
    class NoTemplate:
        chat_template = None

    with pytest.raises(TemplateError, match="chat_template"):
        render_prompt(NoTemplate(), "x")


def test_non_prefix_template_fails_closed():
    class Weird:
        chat_template = "x"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return "PROMPT" if add_generation_prompt else "SOMETHING ELSE"

    with pytest.raises(TemplateError, match="prefix"):
        encode_example(Weird(), Example("q", "a"))


def test_filter_by_tokens(tok):
    short = Example("rewrite", "hello")
    long = Example("rewrite " * 50, "hello " * 50)
    kept, dropped = filter_by_tokens(tok, [short, long], max_len=60)
    assert kept == [short] and dropped == 1
