# SIMORGH — browser-local Persian ONNX chat

## Implemented in this branch
- Direct in-browser inference using the Simorgh `model_int8.onnx` graph and ONNX Runtime Web (WASM).
- Hugging Face tokenizer JSON loaded with the JavaScript Tokenizers package.
- The model graph's `input_ids` + `past_kv` inputs and `logits` + `present_kv` outputs are used for autoregressive generation.
- The app downloads and caches the INT8 weights and tokenizer with the Cache API; the service worker caches the app shell.
- Chat history is stored locally in the browser.
- No hosted inference API or user API key is used. User prompts are processed in the browser after the model is downloaded.

## Model size
Pinned model revision: `a4593a9`.
- `model_int8.onnx`: 13.3 MB
- `tokenizer.json`: 1.07 MB
- ONNX Runtime Web JavaScript/WASM and tokenizer library are additional downloads and are not included in the two figures above.

## Browser requirements and limitations
- Requires a modern browser with WebAssembly; the Hugging Face Tokenizers WebAssembly package is not used, so its SIMD minimum does not apply.
- The app uses ONNX Runtime Web's WASM backend with one thread for iOS Safari compatibility.
- First model load requires internet. Model and tokenizer files are cached by the browser; app-shell files are cached by the service worker. CDN runtime libraries may still need a network connection unless already present in the browser cache.
- Actual inference speed, memory use, and stability must still be confirmed on the target iPhone Safari. This repository change has not been physically tested on that device.
- Simorgh is a 9.6M-parameter research model with a 256-token context and the author warns it is often wrong. It is suitable for testing lightweight Persian generation, not reliable factual or school-answer guarantees.
