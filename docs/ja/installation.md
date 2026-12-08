# インストール

```bash
pip install git+https://github.com/iamtatsuki05/StaticLMs.git
pip install 'staticlms[tracking] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # W&B と TensorBoard を追加
pip install 'staticlms[distributed] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # DeepSpeed を追加(Linux + CUDA)
pip install 'staticlms[model2vec] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # model2vec を追加(to_static_model 用)
pip install 'staticlms[packing] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # trl を追加(packing 用)
pip install 'staticlms[onnx] @ git+https://github.com/iamtatsuki05/StaticLMs.git'      # ONNX Runtime を追加(StaticLMGenerator の backend='onnx' 用)
pip install 'staticlms[serve] @ git+https://github.com/iamtatsuki05/StaticLMs.git'     # FastAPI と Uvicorn を追加(staticlms serve 用)
pip install 'staticlms[truecase] @ git+https://github.com/iamtatsuki05/StaticLMs.git'  # truecase と NLTK を追加(staticlms.truecasing.restore_case 用)
pip install --no-build-isolation 'staticlms[flash-attn] @ git+https://github.com/iamtatsuki05/StaticLMs.git'   # flash-attn をビルドして追加(attn_implementation='flash_attention_2' 用、nvcc が必要)
```

リポジトリを clone して開発環境を整える場合は、次のコマンドを実行します。

```bash
git clone https://github.com/iamtatsuki05/StaticLMs.git
cd StaticLMs
uv sync
```

Python 3.12 以上が必要です。
