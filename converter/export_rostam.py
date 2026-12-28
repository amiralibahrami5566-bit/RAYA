#!/usr/bin/env python3
"""Export Rostam GPT-2 to a dynamic INT8 ONNX graph and verify real decoding."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from onnxruntime.quantization import QuantType, quantize_dynamic

MODEL_ID = os.getenv("ROSTAM_MODEL_ID", "officialmobai/rostam")
OUT = Path(os.getenv("OUTPUT_DIR", "dist"))
MAX_CONTEXT_REQUESTED = int(os.getenv("MAX_CONTEXT", "256"))
MAX_NEW_TOKENS_TEST = int(os.getenv("TEST_NEW_TOKENS", "8"))
LIMIT_BYTES = 200 * 1024 * 1024


class LogitsOnly(torch.nn.Module):
    """Expose only logits and deliberately disable KV-cache for a simple graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        result = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=False,
        )
        return result[0]


def get_context_limit(config):
    value = getattr(config, "n_positions", None)
    if value is None:
        value = getattr(config, "max_position_embeddings", None)
    if value is None or int(value) <= 0:
        raise RuntimeError("Could not determine the model's maximum context length")
    return int(value)


def main():
    if MAX_CONTEXT_REQUESTED < 2:
        raise RuntimeError("MAX_CONTEXT must be at least 2")
    if MAX_NEW_TOKENS_TEST < 1:
        raise RuntimeError("TEST_NEW_TOKENS must be at least 1")

    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = OUT / "tokenizer"
    fp_path = OUT / "rostam-fp32.onnx"
    int8_path = OUT / "rostam-int8.onnx"

    print(f"Loading tokenizer and {MODEL_ID} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = GPT2LMHeadModel.from_pretrained(
        MODEL_ID,
        use_safetensors=True,
    )
    model.eval()
    model.config.use_cache = False

    if model.config.model_type != "gpt2":
        raise RuntimeError(
            f"Expected GPT-2 architecture, received {model.config.model_type!r}"
        )

    embeddings = model.get_input_embeddings()
    embedding_vocab_size = int(embeddings.num_embeddings)
    tokenizer_size = len(tokenizer)
    if tokenizer_size > embedding_vocab_size:
        raise RuntimeError(
            f"Tokenizer has {tokenizer_size} IDs but model embeddings have "
            f"only {embedding_vocab_size} rows"
        )

    for label, token_id in (
        ("bos", tokenizer.bos_token_id),
        ("eos", tokenizer.eos_token_id),
        ("pad", tokenizer.pad_token_id),
    ):
        if token_id is not None and not 0 <= int(token_id) < embedding_vocab_size:
            raise RuntimeError(f"Tokenizer {label}_token_id={token_id} is out of range")

    context_limit = get_context_limit(model.config)
    max_context = min(MAX_CONTEXT_REQUESTED, context_limit)
    if max_context < 2:
        raise RuntimeError(f"Model context is too short: {context_limit}")

    # Use genuine Persian text and the model's own tokenizer for export inputs.
    sample = tokenizer(
        "دستور: سلام.\nپاسخ:",
        return_tensors="pt",
        truncation=True,
        max_length=max_context,
        add_special_tokens=True,
    )
    input_ids = sample["input_ids"].to(dtype=torch.long)
    attention_mask = sample["attention_mask"].to(dtype=torch.long)
    if input_ids.numel() == 0:
        raise RuntimeError("Tokenizer returned an empty sample")
    if int(input_ids.max()) >= embedding_vocab_size:
        raise RuntimeError("Sample contains a token ID outside the model embeddings")

    if tokenizer_dir.exists():
        shutil.rmtree(tokenizer_dir)
    tokenizer.save_pretrained(tokenizer_dir)

    wrapper = LogitsOnly(model).eval()
    print("Exporting dynamic-shape, no-cache ONNX graph ...", flush=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            str(fp_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch", 1: "sequence"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx.checker.check_model(str(fp_path))
    print("Applying dynamic INT8 weight quantization ...", flush=True)
    quantize_dynamic(
        model_input=str(fp_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    onnx.checker.check_model(str(int8_path))

    quantized_graph = onnx.load(str(int8_path), load_external_data=False)
    quant_ops = {
        "DynamicQuantizeLinear",
        "MatMulInteger",
        "QLinearMatMul",
        "ConvInteger",
    }
    quantized_op_count = sum(node.op_type in quant_ops for node in quantized_graph.graph.node)
    if quantized_op_count == 0:
        raise RuntimeError("No INT8 quantization operators were found in the ONNX graph")

    # The full-precision intermediate is not part of the deliverable.
    fp_path.unlink(missing_ok=True)

    print("Validating ONNX inputs and running multi-token Persian generation ...", flush=True)
    session = ort.InferenceSession(
        str(int8_path),
        providers=["CPUExecutionProvider"],
    )
    input_names = {item.name for item in session.get_inputs()}
    output_names = {item.name for item in session.get_outputs()}
    if input_names != {"input_ids", "attention_mask"}:
        raise RuntimeError(f"Unexpected ONNX inputs: {sorted(input_names)}")
    if "logits" not in output_names:
        raise RuntimeError(f"ONNX logits output missing: {sorted(output_names)}")

    ids = sample["input_ids"].cpu().numpy().astype(np.int64, copy=False)
    mask = sample["attention_mask"].cpu().numpy().astype(np.int64, copy=False)
    generated = []
    for _ in range(MAX_NEW_TOKENS_TEST):
        if ids.shape[1] >= max_context:
            break
        logits = session.run(
            ["logits"],
            {"input_ids": ids, "attention_mask": mask},
        )[0]
        if (
            logits.ndim != 3
            or logits.shape[0] != 1
            or logits.shape[1] != ids.shape[1]
            or logits.shape[2] != embedding_vocab_size
        ):
            raise RuntimeError(f"Unexpected logits shape: {logits.shape}")
        if not np.isfinite(logits).all():
            raise RuntimeError("ONNX output contains NaN or Inf")

        next_id = int(np.argmax(logits[0, -1, :]))
        if not 0 <= next_id < embedding_vocab_size:
            raise RuntimeError(f"Generated token ID is out of range: {next_id}")
        generated.append(next_id)
        ids = np.concatenate(
            [ids, np.asarray([[next_id]], dtype=np.int64)],
            axis=1,
        )
        mask = np.concatenate(
            [mask, np.ones((1, 1), dtype=np.int64)],
            axis=1,
        )
        if tokenizer.eos_token_id is not None and next_id == tokenizer.eos_token_id:
            break

    if not generated:
        raise RuntimeError("ONNX model did not generate any new tokens")

    generated_text = tokenizer.decode(generated, skip_special_tokens=True)
    if not generated_text.strip() and (
        tokenizer.eos_token_id is None or generated[0] != tokenizer.eos_token_id
    ):
        raise RuntimeError("Generated token sequence decoded to empty text")

    size_bytes = int8_path.stat().st_size
    if size_bytes >= LIMIT_BYTES:
        raise RuntimeError(
            f"Quantized model is {size_bytes / 1048576:.1f} MiB; "
            "the required limit is below 200 MiB"
        )

    result = {
        "status": "PASS",
        "model_id": MODEL_ID,
        "architecture": "GPT2LMHeadModel",
        "onnx_file": int8_path.name,
        "onnx_bytes": size_bytes,
        "onnx_mib": round(size_bytes / 1048576, 2),
        "under_200_mib": True,
        "quantization": "dynamic-int8",
        "quantization_operator_count": quantized_op_count,
        "max_context": max_context,
        "tokenizer_size": tokenizer_size,
        "embedding_vocab_size": embedding_vocab_size,
        "generated_token_count": len(generated),
        "generated_text": generated_text,
        "logits_shape_last_step": [
            1,
            int(ids.shape[1] - 1),
            embedding_vocab_size,
        ],
        "providers": session.get_providers(),
    }
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "model_id": MODEL_ID,
                "architecture": "GPT2LMHeadModel",
                "max_context": max_context,
                "tokenizer_class": tokenizer.__class__.__name__,
                "tokenizer_size": tokenizer_size,
                "embedding_vocab_size": embedding_vocab_size,
                "quantization": "dynamic-int8",
                "graph": int8_path.name,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (OUT / "test-result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
