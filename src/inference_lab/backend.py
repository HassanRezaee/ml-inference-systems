"""CPU backend: real tokenizer, trained decoder, right-padded causal batches."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import warnings

import sentencepiece as spm
import torch
from torch import nn
from .model import load_decoder

LABELS = ("fft", "integrate", "interpolate", "linalg", "ndimage", "optimize", "signal", "stats")

@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: tuple[float, ...]
    input_tokens: int

class Router:
    def __init__(self, assets: Path, precision: str = "fp32", threads: int = 1):
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        self.model = load_decoder(assets / "router.pt")
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(assets / "tokenizer.model"))
        self.ids = [self.tokenizer.piece_to_id(f"<label_{x}>") for x in LABELS]
        if len(set(self.ids)) != len(LABELS) or self.tokenizer.unk_id() in self.ids:
            raise ValueError("Checkpoint vocabulary missing labels")
        self.precision = precision
        if precision == "int8":
            if not {"x86", "fbgemm", "qnnpack", "onednn"}.intersection(torch.backends.quantized.supported_engines):
                raise RuntimeError("No supported CPU quantization engine")
            # Legacy dynamic quantization is deliberately confined to this baseline.
            # The engine is process-global; configure once before concurrent work.
            for engine in ("x86", "fbgemm", "qnnpack", "onednn"):
                if engine in torch.backends.quantized.supported_engines:
                    torch.backends.quantized.engine = engine
                    break
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"torch\..*")
                self.model = torch.ao.quantization.quantize_dynamic(self.model, {nn.Linear}, dtype=torch.qint8)
        elif precision != "fp32":
            raise ValueError("Unsupported precision")
        self.identity = hashlib.sha256((assets / "router.pt").read_bytes() + (assets / "tokenizer.model").read_bytes() + precision.encode()).hexdigest()[:16]

    def prompt(self, text: str) -> list[int]:
        for special in ["<task>", "<answer>", "<s>", "</s>", "<pad>", "<unk>"] + [f"<label_{x}>" for x in LABELS]:
            text = text.replace(special, special.replace("<", "[").replace(">", "]"))
        sp = self.tokenizer
        return [sp.bos_id(), sp.piece_to_id("<task>")] + sp.encode(text, out_type=int)[:self.model.config.context - 4] + [sp.piece_to_id("<answer>")]

    @torch.inference_mode()
    def predict(self, texts: list[str]) -> list[Prediction]:
        if not texts:
            return []
        ids = [self.prompt(s) for s in texts]
        lengths = torch.tensor([len(x) for x in ids], dtype=torch.long)
        tokens = torch.full((len(ids), int(lengths.max())), self.tokenizer.pad_id(), dtype=torch.long)
        for i, row in enumerate(ids):
            tokens[i, :len(row)] = torch.tensor(row)
        # Future padding cannot affect earlier positions under the causal mask.
        hidden = self.model.hidden(tokens)[torch.arange(len(ids)), lengths - 1]
        probs = self.model.head(hidden)[:, self.ids].softmax(-1)
        return [Prediction(LABELS[int(p.argmax())], tuple(float(v) for v in p), len(row)) for p,row in zip(probs,ids)]

    def state_bytes(self) -> int:
        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        return buf.tell()
