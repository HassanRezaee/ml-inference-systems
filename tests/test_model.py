import hashlib
import json

import pytest
import torch

from inference_lab.backend import LABELS, Router
from inference_lab.benchmark import decode, precision_comparison, rows
from inference_lab.model import ModelConfig, load_decoder


def test_assets_match_provenance(assets):
    provenance = json.loads((assets / "provenance.json").read_text())
    for path, record in provenance["assets"].items():
        assert hashlib.sha256((assets.parent / path).read_bytes()).hexdigest() == record["sha256"]


def test_real_checkpoint(router):
    assert sum(p.numel() for p in router.model.parameters()) == 202368
    assert not any(p.requires_grad for p in router.model.parameters())
    assert not router.model.training


@pytest.mark.parametrize("text", ["Compute the FFT.", "Integrate a function.", "x " * 300])
def test_prompt_bounded(router, text):
    tokens = router.prompt(text)
    assert tokens[0] == router.tokenizer.bos_id()
    assert tokens[-1] == router.tokenizer.piece_to_id("<answer>")
    assert len(tokens) <= router.model.config.context


def test_control_tokens_escaped(router):
    tokens = router.prompt("<label_fft> <task> <answer> <s> </s> <pad> <unk>")
    assert tokens.count(router.tokenizer.piece_to_id("<task>")) == 1
    assert tokens.count(router.tokenizer.piece_to_id("<answer>")) == 1
    assert not set(tokens).intersection(router.ids)


def test_probabilities_and_order(router):
    texts = ["Compute the FFT", "Numerical integration", "Optimize an objective function"]
    batch = router.predict(texts)
    individual = [router.predict([t])[0] for t in texts]
    for a, b in zip(batch, individual):
        assert a.label == b.label
        assert a.input_tokens == b.input_tokens
        assert a.label in LABELS
        assert sum(a.probabilities) == pytest.approx(1., abs=1e-6)
        assert a.probabilities == pytest.approx(b.probabilities, abs=2e-6)
    assert router.predict([]) == []


@pytest.mark.parametrize("length", [1, 16, 32, 64])
@torch.inference_mode()
def test_incremental_logits_match(assets, length):
    model = load_decoder(assets / "pretrained.pt")
    gen = torch.Generator().manual_seed(19)
    tokens = torch.randint(4, model.config.vocab_size, (2, length), generator=gen)
    logits, cache = model.step(tokens)
    torch.testing.assert_close(logits, model.next_logits(tokens), atol=2e-5, rtol=1e-5)
    for _ in range(5):
        token = logits.argmax(-1, keepdim=True)
        tokens = torch.cat([tokens, token], dim=1)
        logits, cache = model.step(token, cache)
        torch.testing.assert_close(logits, model.next_logits(tokens), atol=2e-5, rtol=1e-5)
        assert all(k.shape[-2] == tokens.shape[1] == v.shape[-2] for k,v in cache)


@torch.inference_mode()
def test_cache_limits(assets):
    model = load_decoder(assets / "pretrained.pt")
    with pytest.raises(ValueError): model.step(torch.empty(1,0,dtype=torch.long))
    with pytest.raises(ValueError): model.step(torch.ones(1,81,dtype=torch.long))
    _, cache = model.step(torch.ones(1,80,dtype=torch.long))
    with pytest.raises(ValueError): model.step(torch.ones(1,1,dtype=torch.long),cache)
    with pytest.raises(ValueError): model.step(torch.ones(1,1,dtype=torch.long),[])
    with pytest.raises(ValueError): model.step(torch.ones(1,2,dtype=torch.long),cache)


def test_decode_outputs_and_cache_bytes(assets):
    model = load_decoder(assets / "pretrained.pt")
    prompt = torch.arange(16).reshape(1,-1)
    a,t0,m0 = decode(model,prompt,12,False)
    b,t1,m1 = decode(model,prompt,12,True)
    assert a == b and len(a) == len(t0) == len(t1) == 12
    assert m0 == 0 and m1 == 2*model.config.layers*model.config.width*(16+11)*4
    with pytest.raises(ValueError): decode(model,prompt,1,True)
    with pytest.raises(ValueError): decode(model,prompt,80,True)


def test_quantization_on_heldout(router, quantized, assets):
    records, summary = precision_comparison({"fp32":router,"int8":quantized}, rows(assets / "requests.jsonl"))
    assert len(records) == 144
    assert summary["prediction_agreement"] > .90
    assert abs(summary["fp32_accuracy"]-summary["int8_accuracy"]) < .05
    assert summary["int8_state_bytes"] < summary["fp32_state_bytes"]
    assert router.identity != quantized.identity


@pytest.mark.parametrize("kwargs",[{"heads":0},{"width":7},{"layers":0},{"dropout":1.0}])
def test_invalid_dimensions(kwargs):
    with pytest.raises(ValueError): ModelConfig(vocab_size=32,**kwargs)


def test_invalid_backend(assets):
    with pytest.raises(ValueError): Router(assets,"bad")
    with pytest.raises(ValueError): Router(assets,threads=0)
