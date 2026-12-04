# インストール

```bash
pip install git+https://github.com/iamtatsuki05/staticlm.git
pip install 'staticlm[tracking] @ git+https://github.com/iamtatsuki05/staticlm.git'   # W&B と TensorBoard も入れる
pip install 'staticlm[distributed] @ git+https://github.com/iamtatsuki05/staticlm.git'   # DeepSpeed も入れる(Linux + CUDA)
pip install 'staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm.git'   # model2vec も入れる(to_static_model 用)
pip install 'staticlm[packing] @ git+https://github.com/iamtatsuki05/staticlm.git'   # trl も入れる(packing 用)
pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'      # ONNX Runtime も入れる(StaticLMGenerator の backend='onnx' 用)
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'     # FastAPI と Uvicorn も入れる(staticlm serve 用)
pip install 'staticlm[truecase] @ git+https://github.com/iamtatsuki05/staticlm.git'  # truecase と NLTK も入れる(staticlm.truecasing.restore_case 用)
pip install --no-build-isolation 'staticlm[flash-attn] @ git+https://github.com/iamtatsuki05/staticlm.git'   # flash-attn をコンパイルして入れる(attn_implementation='flash_attention_2' 用、nvcc が要る)
```

開発する場合:

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 以上が必要です。
