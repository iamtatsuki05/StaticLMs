# インストール

```bash
pip install git+https://github.com/iamtatsuki05/staticlm.git
pip install 'staticlm[tracking] @ git+https://github.com/iamtatsuki05/staticlm.git'   # W&B と TensorBoard を追加
pip install 'staticlm[distributed] @ git+https://github.com/iamtatsuki05/staticlm.git'   # DeepSpeed を追加(Linux + CUDA)
pip install 'staticlm[model2vec] @ git+https://github.com/iamtatsuki05/staticlm.git'   # model2vec を追加(to_static_model 用)
pip install 'staticlm[packing] @ git+https://github.com/iamtatsuki05/staticlm.git'   # trl を追加(packing 用)
pip install 'staticlm[onnx] @ git+https://github.com/iamtatsuki05/staticlm.git'      # ONNX Runtime を追加(StaticLMGenerator の backend='onnx' 用)
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'     # FastAPI と Uvicorn を追加(staticlm serve 用)
pip install 'staticlm[truecase] @ git+https://github.com/iamtatsuki05/staticlm.git'  # truecase と NLTK を追加(staticlm.truecasing.restore_case 用)
pip install --no-build-isolation 'staticlm[flash-attn] @ git+https://github.com/iamtatsuki05/staticlm.git'   # flash-attn をビルドして追加(attn_implementation='flash_attention_2' 用、nvcc が必要)
```

リポジトリを clone して開発環境を整える場合は、次のコマンドを実行します。

```bash
git clone https://github.com/iamtatsuki05/staticlm.git
cd staticlm
uv sync
```

Python 3.12 以上が必要です。
