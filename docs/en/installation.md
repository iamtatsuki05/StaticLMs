# Installation

```bash
pip install git+https://github.com/iamtatsuki05/staticlm.git
pip install 'staticlm[tracking] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with W&B and TensorBoard
pip install 'staticlm[distributed] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with DeepSpeed (Linux + CUDA)
pip install 'staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with model2vec, for to_static_model
pip install 'staticlm[packing] @ git+https://github.com/iamtatsuki05/staticlm.git'   # with trl, for packing
pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'      # with ONNX Runtime, for StaticLMGenerator(backend='onnx')
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'     # with FastAPI and Uvicorn, for staticlm serve
pip install 'staticlm[truecase] @ git+https://github.com/iamtatsuki05/staticlm.git'  # with truecase and NLTK, for staticlm.truecasing.restore_case
pip install --no-build-isolation 'staticlm[flash-attn] @ git+https://github.com/iamtatsuki05/staticlm.git'   # flash-attn, compiled for attn_implementation='flash_attention_2' (needs nvcc)
```

To set up a local development environment:

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

StaticLM requires Python 3.12 or later.
