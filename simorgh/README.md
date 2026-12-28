# SIMORGH — standalone Persian assistant prototype

This is a separate web app inside the RAYA repository, served at `/RAYA/simorgh/` when GitHub Pages is enabled.

## Current status
- Responsive Persian RTL interface and visual identity: implemented.
- Chat input, suggestion prompts, and local conversation history: implemented.
- AI inference: **not connected yet**. The UI explicitly says so; the current reply is a placeholder, not model output.
- Candidate Persian model (Simorgh): must be evaluated for actual conversational quality and browser compatibility before integration.
- Model size must be reported from the exact downloadable artifacts (weights + tokenizer + runtime files), not guessed from parameter count. Initial reported weights are about 13.3 MB INT8 or 38.5 MB FP32, plus tokenizer/runtime assets; verify the exact files and total download before choosing.

## Next engineering steps
1. Inspect the exact model repository, license, ONNX graph, tokenizer, and required runtime.
2. Build a separate Safari test harness and record actual download size, storage needs, memory behavior, and Persian task results.
3. Integrate only if inference succeeds on the target iPhone Safari.
