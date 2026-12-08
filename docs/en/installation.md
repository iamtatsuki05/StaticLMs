# Installation

```bash
pip install git+https://github.com/iamtatsuki05/StaticLMs.git
pip install 'staticlms[tracking] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with W&B and TensorBoard
pip install 'staticlms[distributed] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with DeepSpeed (Linux + CUDA)
pip install 'staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with model2vec, for to_static_model
pip install 'staticlms[packing] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # with trl, for packing
pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs.git'      # with ONNX Runtime, for StaticLMGenerator(backend='onnx')
pip install 'staticlms[serve] @ git+https://github.com/iamtatsuki05/StaticLMs.git'     # with FastAPI and Uvicorn, for staticlms serve
pip install 'staticlms[truecase] @ git+https://github.com/iamtatsuki05/StaticLMs.git'  # with truecase and NLTK, for staticlms.truecasing.restore_case
pip install --no-build-isolation 'staticlms[flash-attn] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # flash-attn, compiled for attn_implementation='flash_attention_2' (needs nvcc)
```

To set up a local development environment:

```bash
git clone https://github.com/iamtatsuki05/StaticLMs.git
cd StaticLMs
uv sync
```

StaticLMs requires Python 3.12 or later.
