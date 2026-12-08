# 学習と評価

## 学習のループ

学習には `transformers.Trainer` をそのまま使い、StaticLMs 独自のループは持ちません。checkpoint・再開・logging(`report_to`)・seed・評価間隔・bf16 混合精度はいずれも Trainer の機能です。`report_to: wandb` や `report_to: tensorboard` を使うときは `tracking` extra をインストールしてください(`pip install 'staticlms[tracking]'`。[tracking.md](tracking.md)を参照)。`StaticLMTrainer` で拡張しているのは次の 1 点です。

- `log`: 毎回の log に throughput・入力トークン数・パラメータのノルム・perplexity・GPU メモリ使用量を追加し、記録する学習 loss が NaN または無限大になった時点で `RuntimeError` を送出します([log する指標](#log-する指標)を参照)。

optimizer の 1 step あたりのトークン数は `per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps x block_size` で、同梱の設定を GPU 1 枚で動かすと 32,768 トークンになります([batch size とメモリ](#batch-size-とメモリ)を参照)。複数 GPU では各プロセスが毎 batch で自分の担当分を読みます([distributed.md](distributed.md)を参照)。

## データ

`staticlms train` と `staticlms eval` は transformers の example script `run_clm.py` および `run_mlm.py`(v4.55.0)と同じ手順と引数名でテキストを前処理します([configuration.md](configuration.md#各引数の説明の参照先)を参照)。

1. `datasets.load_dataset` でテキストを読み込みます。指定方法は `dataset_name`(および `dataset_config_name`)による Hub の id またはローカルディレクトリ、あるいは `train_file` と `validation_file` によるファイル指定です。`.txt` は 1 行 1 テキストとして読み、`.csv`・`.json`・`.jsonl`・`.parquet` は `text` 列(なければ最初の列)を読みます。ローカルパスと `hf://` パスの両方に対応しており、validation split がない場合は train split の先頭 `validation_split_percentage` %(既定は 5)を validation 用に分けます。
2. `static_model_name_or_path` の tokenizer(`AutoTokenizer`)で各テキストをトークン化します。既定の `add_special_tokens: true` では `tokenizer(text)` と同じく tokenizer 自身の template に従って前後に特殊トークンを付けます。potion の tokenizer では前に `[CLS]`(id 2)と後ろに `[SEP]`(id 3)、Llama の tokenizer では前に BOS が付き、GPT-2 の tokenizer では何も付きません。`append_eos_token: true` を指定すると、さらに各テキストの末尾に tokenizer の EOS を付与します([テキストの終わり](#テキストの終わり)を参照)。
3. `group_texts` が 1,000 テキストごとの batch 内でトークン列を連結し、`block_size` トークンずつの固定長ブロックに分割します(`block_size` の既定値かつ上限は Transformer の `max_position_embeddings` です)。1 つのブロックが 2 つのテキストの境界をまたぐこともあり、各 batch で最後の 1 ブロックに満たなかった末尾の余りは切り捨てられます。
4. Trainer は epoch ごとに `seed` で決まるランダム順でブロックを読みます。epoch 数は `num_train_epochs` で決まり、`max_steps` を指定した場合はそちらが優先されてブロックを一巡するたびに次の epoch へ入ります。`max_train_samples` と `max_eval_samples` を指定すると先頭の指定ブロック数だけを使います。

保存される各ブロックが持つ列は `input_ids` のみで、ラベルは batch ごとに collator が作ります。因果言語モデルでは `input_ids` のコピーを作り(1 トークンずらす処理はモデル内部で行います)、masked language model ではマスク位置の元のトークン id をラベルにします([masked language model](#masked-language-model)を参照)。

`run_clm.py` および `run_mlm.py` との違いは次のとおりです。

- 空文字列や空白のみのテキストは除外します。`run_clm.py` ではそれぞれが `[CLS] [SEP]` に変換されてしまいます(wikitext-2 の validation split では 3,760 行のうち 1,299 行が空行です)。
- `add_special_tokens: false` にすると `[CLS]` や `[SEP]` を挟まず本文トークンだけを残します。同梱の WikiText-103 用設定はこの指定を使っています。
- ブロックには `input_ids` のみを保持し、tokenizer の `attention_mask` と `token_type_ids` は保存しません。全ブロックが固定長で埋まるため mask はすべて 1 になり、GPT-2 の Transformer に `token_type_ids` を渡すと不要な token type 埋め込みが加算されるためです。また `run_clm.py` はキャッシュ内に `labels` も重複保存しますが、StaticLMs は collator で batch ごとに作るため、キャッシュにはブロックを 1 回だけ保存します。
- `block_size` の既定値は Transformer の `max_position_embeddings`(同梱の言語モデルでは 512)であり、これを超える値は指定できません。`run_clm.py` は tokenizer の `model_max_length` を上限 1,024 で使います。
- `.parquet`(FineWeb など)を入力ファイルに指定できます。また `dataset_name` とファイル指定を併用した場合は、ファイルを無視せずエラーにします。`train_file` と `validation_file` は独立に読むため、評価を行わない run では `validation_file` を読み込みません。
- `streaming` には validation split(`validation_file` または validation split を持つ dataset)が必須で、ない場合はエラーになります。`run_clm.py` のようにストリームの行番号で振り分けると、dataloader の各 worker が担当 shard を 0 から数えてしまい、学習時と `staticlms eval` で異なる行が選ばれるためです。
- トークン化するのはその run で実際に使う split のみです(train split と、`eval_strategy` で評価を行う場合の validation split)。`run_clm.py` は全 split をトークン化します。
- 各ブロックは長さ `block_size` の int32 id の list として保存されます。

切り捨てられる末尾トークン数は、テキストが 1,000 件ずつの batch にどう区切られるかで決まります(`preprocessing_num_workers` もテキストをその個数の連続 shard に分割するため影響します)。平均では 1 batch あたり半ブロック分が切り捨てられます。FineWeb の 1,048,581 文書(約 706M トークン)のファイルでは約 `1,049 batch x 256 = 270k` トークンで全体の約 0.04% にあたります(先頭 20,000 文書の標本での実測は 1 batch 平均 320 トークンでした)。

以前のバージョンの StaticLMs ではファイル全体を 1 本に連結してから分割していたため切り捨ては 512 トークン未満で、ランダム位置から重複ありで切り出す `train_windows: random` も備えていました。現在のバージョンでは各 batch 内で `block_size` の倍数位置から切り出し、1 epoch で各ブロックを 1 回ずつ読む方式に統一しており、`train_windows: random` は廃止されています。

### テキストの終わり

因果言語モデルが文末で生成を止めることを学習するには、学習データの各テキストが何らかの終端トークンで終わっている必要があります。特殊トークンの属性名と実際の挙動は一致しないことがあるため、`staticlms train` は tokenizer がサンプルテキストの前後に実際に付与するトークンから終端トークンを判定します。たとえば BERT の tokenizer は EOS 属性を持たず `[SEP]` で文を終え、GPT-2 の tokenizer は EOS 属性を持っていても自動では付与しません。Llama の tokenizer が EOS を付与するのは `add_eos_token=True` で構築された場合のみです。`tokenizer.json` から読み込んだ保存済みの Llama tokenizer に対して後から `tokenizer.add_eos_token = True` を代入すると、`add_bos_token`(読み込み時は false)をもとに template が再構築されて先頭の BOS が消えてしまいます。

| tokenizer | トークン化結果 | 学習される終了トークン |
|---|---|---|
| BERT WordPiece(potion) | `[CLS] text [SEP]` | `[SEP]` |
| `add_eos_token=True` の Llama、T5 | `<s> text </s>`、`text </s>` | `</s>` |
| 既定の GPT-2、既定の Llama | `text`、`<s> text` | なし(下記エラーで停止) |
| GPT-2 または Llama で `append_eos_token: true` | `text <eos>`、`<s> text </s>` | EOS |

`add_special_tokens: true` の状態でテキスト末尾に終端トークンが付かない因果言語モデルを学習しようとすると、データ読み込み前にエラーで停止し、対処方法が表示されます。1 つ目は各テキスト末尾に EOS を付与する `append_eos_token: true` の指定です。2 つ目は開始トークンを消さずに EOS を追加できる tokenizer(GPT-2 など)に限って案内される方法で、`tokenizer.add_eos_token = True` を設定して tokenizer を保存し直します。3 つ目は `add_special_tokens: false` にして終端トークンなしで学習する方法で、この場合は生成が常に `max_new_tokens` まで続きます。なお EOS を持たない tokenizer(potion など)や、`add_special_tokens` ですでに終端トークンが付く tokenizer では `append_eos_token` は指定できません。`append_eos_token: true` を指定したときだけ、トークンブロックの `token_blocks.json` や `train_sources` の記録にその値が書き込まれます(未指定時は以前のバージョンと同じファイル形式を保ちます)。

### キャッシュとオフラインのノード

`datasets.map` による 2 段階の処理(トークン化とブロック分割)は、`datasets` のキャッシュ `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)に Arrow ファイルを書き込みます。入力テキスト・tokenizer・`add_special_tokens`・`block_size` が同じであれば、次回以降は再トークン化せずキャッシュを再利用します(`overwrite_cache: true` で再作成できます)。初回実行時には生テキストの Arrow 変換データや Hub からのダウンロードデータも同じ場所に保存されます。FineWeb の 20,000 文書での実測では 1 トークンあたり生テキスト列が 4.6 バイト、トークン化後が 4.0 バイト、int32 の `input_ids` ブロックが 4.0 バイトでした。706M トークンの FineWeb ファイル 1 本では、2.15 GB の元ファイルに加えて約 9 GB のキャッシュを使います。Apple M シリーズのノート PC(1 プロセス)でのトークン化所要時間は約 5 分(13.7M トークンの標本で 6 秒)で、`preprocessing_num_workers` で複数プロセスに並列化できます。他ジョブと競合する共有ディスクは避け、ノードローカルのディスクや scratch 領域を指定してください。

```bash
export HF_DATASETS_CACHE=/local/scratch/$USER/hf_datasets
```

インターネットに接続できない計算ノードで動かす場合は、`train_file` と `validation_file` にローカルファイルを指定するか、通信可能なノードで事前に `HF_DATASETS_CACHE` を作成(1 回実行するか `datasets.load_dataset(name, config)` を実行)した上で計算ノード側で `HF_HUB_OFFLINE=1` と `HF_DATASETS_OFFLINE=1` を設定します。static なモデル(`static_model_name_or_path` の埋め込み表と tokenizer、および指定時は `output_static_model_name_or_path`)も同様に Hub キャッシュ(`HF_HOME`)から読むため、同じ `HF_HOME` に `hf download minishlab/potion-base-8M` などで事前取得しておきます(`static_model_revision` 固定時は `--revision` も付与)。`streaming: true` にするとキャッシュを作らず学習・評価を進めながら逐次トークン化しますが、ファイル順での読み込みになり `max_steps` が必須となるほか、実行のたびにトークン化し直します。`examples/config/eval/lm_fineweb.yaml` はこの仕組みを使って、ファイル全体を変換せずに評価用ファイルの先頭 4,033 ブロックだけを採点しています。

以前のバージョンにあった `staticlm-prepare` が生成した `.bin` ファイルは読み込めません。同じコーパスを使うには元のデータを直接指定してください。`wikitext103_potion8m` に相当する指定は `dataset_name: Salesforce/wikitext`・`dataset_config_name: wikitext-103-raw-v1`・`add_special_tokens: false` であり、`fineweb_potion8m` に相当する指定は FineWeb の 2 つの parquet ファイルを `train_file` と `validation_file` に渡す形です(`examples/config/train/lm_baseline_fineweb.yaml` を参照)。1,000 テキストの最初の batch より後ろでは batch 末尾の余りの分だけブロック境界がずれるため、旧 `.bin` で測った validation スコアとはビット単位では一致しません。比較実験ではすべてのモデルを同一パイプラインで揃えて評価してください。また CLI 引数はファイルや split 単位の指定であり文書番号の範囲は切り出せないため、`examples/config/eval/lm_fineweb.yaml` の `max_eval_samples: 4033` で旧 `valid`(先頭 3,000 文書)は再現できますが、旧 `test`(3,000〜6,000 番目の文書)に対応する指定はありません。

### トークンブロックのディレクトリ

`staticlms tokenize` はテキストファイルを一度だけ固定長ブロックに分割してディレクトリに保存します。`staticlms train` と `staticlms eval` は生テキストの代わりにこのディレクトリを直接読み込めます。

```bash
staticlms tokenize examples/config/tokenize/fineweb.yaml        # data/token_blocks/fineweb_000
staticlms tokenize examples/config/tokenize/fineweb.yaml \
  --text_file hf://datasets/HuggingFaceFW/fineweb/sample/10BT/007_00000.parquet \
  --output_dir data/token_blocks/fineweb_007
staticlms train examples/config/train/lm_baseline_fineweb_blocks.yaml
```

生成されるブロックは同じ `static_model_name_or_path`・`block_size`・`add_special_tokens`・`append_eos_token`・`keep_linebreaks`・`preprocessing_num_workers` で上の手順 1〜3 をファイル全体に適用したものと一致します。`validation_file` 未指定の `train_file` のような先頭 5% の分割は行いません(常にファイル全体を格納)。保存形式は `datasets.Dataset.save_to_disk` の Arrow ディレクトリで、長さ `block_size` の `input_ids` 列 1 つを語彙サイズに応じた最小の符号なし整数型(potion の 29,528 語彙なら uint16)で格納します。最後にメタデータ `token_blocks.json`(元ファイル・静的モデル・語彙数とトークン列の SHA-256・各種設定・総ブロック数)を書き出します。FineWeb の `000_00000.parquet` 先頭 19,990 文書(512 トークン × 26,726 ブロック、13.7M トークン)での実測容量は 1 トークンあたり 2.0 バイトでした(生テキスト学習時に残る `datasets` キャッシュは 12.6 バイト/トークン)。

作業用の `cache_dir` には `datasets` の中間 Arrow ファイル(同標本で 14.6 バイト/トークン)および tokenizer や `hf://` ファイルのダウンロード(`cache_dir/hub`)が置かれます(オフライン環境では事前に `cache_dir/hub` へ配置してください)。`HF_DATASETS_CACHE` や Hub キャッシュには一切書き込まず、`output_dir`(未作成または空ディレクトリが必須)には完成データだけが残ります。`cache_dir` はローカルディスク上に取り、完了後に削除してください。

`train_blocks` と `validation_blocks` には 1 つ以上のディレクトリを指定でき、指定順に連結して memory map で読みます。取り出される id は通常の Python int になるため学習 batch は生テキスト時と同一です。`max_train_samples` と `max_eval_samples` は連結後の先頭からブロックを切り出し、`staticlms eval` は使用した `validation_blocks` を結果 JSON に記録します。

- テキスト読み込み・分割・packing 系の引数(`dataset_name`、`dataset_config_name`、`train_file`、`validation_file`、`validation_split_percentage`、`keep_linebreaks`、`streaming`、`preprocessing_num_workers`、`overwrite_cache`、`packing`)は併用できません。packing には分割前の文書単位が必要であり、すでに memory map されているデータに streaming を重ねる意味もないためです。
- `train_blocks` での学習中に評価も行う場合は `validation_blocks` の指定が必須です。
- ディレクトリに `token_blocks.json` がない場合、記録されたブロック数と実データ数が食い違う場合、または語彙・`block_size`・`add_special_tokens`・`append_eos_token` が実行設定と異なる場合は、学習や評価を始める前に停止します。語彙照合はトークン列で行うため、語彙を変えずに tokenizer の template だけを変更した場合(`add_eos_token=True` での再保存など)はディレクトリを作り直してください。また `block_size` 未指定時はモデルの `max_position_embeddings` が使われるため、より短いブロックを読むときはその長さを `block_size` に明示してください。
- 読み込み対象のブロック(`max_train_samples` 指定時はその範囲)に語彙外の id が含まれている場合も起動時に停止します。
- 起動のたびに全ブロックを走査すると、ネットワーク上の volume では時間がかかります(512 トークンの 74 ディレクトリ、計 45.2B トークン・84 GiB で、page cache なしでは走査に 286 秒・オープンに 152 秒、キャッシュ済みでも 10 秒と 8 秒)。そのため `staticlms tokenize` は書き出し直後に一度だけ全ブロックを検査し、最大 id と各 Arrow ファイルのサイズ・更新時刻を `token_blocks_verified.json` に保存します。以降の run はブロック本体を読まずにこの記録からディレクトリ全体を即座に検証します。Arrow ファイルのサイズや更新時刻が変わっていたり記録が破損していたりすると停止し、再検証コマンドを案内します。ナノ秒精度で更新時刻を保つコピー(`cp -a` や 3.1 以降の `rsync -a`)なら記録は有効なままですが、`cp -r` では無効になります。以前のバージョンで作成したディレクトリには `staticlms.data.verify_token_blocks(directory)` で検証記録を追加できます(記録がなければ従来どおり起動時に走査します)。
- Arrow ディレクトリを開く際は record batch ごとのヘッダを読み込みます。`save_to_disk` の既定である 1,000 行単位では FineWeb 1 ファイル(139 万ブロック)で 1,392 個の batch ができ、ネットワーク volume 上のコールド状態で 1 ディレクトリあたり 2.55 秒かかりましたが、10 万行単位なら 0.05 秒で済みます。そのため `staticlms tokenize` は検証記録を書く前に 10 万行単位(`BATCH_ROWS`)で Arrow ファイルを書き直します。以前のバージョンで作成したディレクトリも `staticlms.data.compact_token_blocks(directory)` で同じ形式に再編成でき、元の行データは変わりません。元のファイルは `<name>.uncompacted` にリネームしてパス一覧を返します(NFS 上で上書き rename すると他ノードの実行中プロセスからファイルが消えるため、既存の学習プロセスが終了してから削除してください)。有効な検証記録があればファイル単位で更新し、なければ最後に全件検査して記録を作ります。

`join_token_blocks: true` を指定すると、ディレクトリを作り直さずに保存時より長い `block_size` で `train_blocks` や `validation_blocks` を読めます(`train_sources` は生テキストを `block_size` で切るため結合読み込みには非対応です)。`block_size` が保存ブロック長の整数倍 `k`(たとえば 512 トークンのディレクトリに対して 2048)であれば、バッチ取得時に連続する `k` ブロックを memory map から 1 ブロックとして読み出します。`n` ブロックのディレクトリからは `n // k` 個のブロックが得られ、ディレクトリ境界をまたぐ結合は行いません(`max_train_samples` と `max_eval_samples` は結合後のブロック数で数えます)。`block_size` が整数倍でない場合やブロック長の異なるディレクトリを混ぜた場合は起動前に停止し、`join_token_blocks` 未指定で短いブロックを読もうとした場合は必要な倍率 `k` をエラーで案内します。

結合されたブロックは 1,000 テキストの batch(または `preprocessing_num_workers` の担当 shard)の終端をまたぐ箇所を除けば連続したトークン列になります。最初の batch 内では生テキストを最初から `block_size` で切ったブロックと一致しますが、以降の batch では位置がずれます。最初から大きい `block_size` で切ると batch 終端で最大 `block_size - 1` トークンが捨てられるのに対し、小さいブロックで保存したディレクトリは保存ブロック 1 個未満しか捨てておらず、1 batch あたり最大 `k - 1` 個分の保存ブロックが多く残っているためです。保存時に batch 末尾の端数(最後のテキストの末尾と `[SEP]` を含む)が切り捨てられているため、その境界をまたぐ結合ブロックでは途中で切れたテキストの直後に次 batch 先頭テキストの `[CLS]` が並びます。この境界を含む結合ブロックは 1 batch あたり最大 1 個(FineWeb では 1 batch 約 1,300 個の 512 ブロックに対し、2,048 結合ブロック約 330 個につき最大 1 個、境界が一致すれば 0 個)です。最初から 2,048 で切ったブロックとはデータ列が完全には一致しないため、比較実験ではどちらかの方式に揃えてください。Trainer と `evaluate_language_model` は結合ブロックを通常のブロックと同様に扱いますが、`research/` の `span_lm` モデルでは拒否されます。

複数ファイルを 1 本ずつ個別にトークン化した場合も、全ファイルを 1 回の run でまとめて読んだ場合とはブロック境界がわずかに異なります(ファイルごとに最終 batch の端数が捨てられ、`preprocessing_num_workers` もファイル単位で分割されるためです)。比較する run 同士では前処理方式を揃えてください。

### 学習しながらソースを読む

`train_sources` を使うと、トークン化済みデータ全体をディスクに保存せず、複数データソースを読みながら学習できます。各要素は `NAME=PATH[,PATH...]` の形式で、ローカルや `hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet` のような URL の Parquet ファイル(glob は名前順展開)やトークンブロックのディレクトリを並べたリストです(先頭から順に読み込み)。バックグラウンドの worker プロセス(`source_workers`、既定は使用可能 CPU 数 - 1)が 1,000 行単位で上の手順 1〜3 と同じ規則でブロックを作るため、空行を含まないファイルからは `staticlms tokenize` と同一のブロックが得られます。専用スレッドが固定長キューへ先回りして積み、リモートファイルは 2 本分まで `source_cache_dir`(既定は一時ディレクトリ)へダウンロードして読み終わり次第削除する仕組みです。

```yaml
train_sources:
  - web=hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet
  - books=data/token_blocks/books
train_source_weights: [3, 1]      # 4 ブロックごとに web を 3、books を 1
max_train_samples: 1000000        # ブロック数。max_steps はここから決まる
dataloader_num_workers: 0         # ソースは自前のプロセスで読む
```

- 順序: 連続する 16 単位(Parquet なら 1,000 行、ディレクトリなら 1,024 ブロックが 1 単位)のブロックを、`data_seed`(未指定時は `seed`)で決まる順列でシャッフルします。予算(`max_train_samples`)を指定すると各ソースの比率に応じた先頭ブロック群が読まれ、含まれるブロック集合は事前トークン化ディレクトリに `max_train_samples` を指定した場合と一致します(大きい予算は小さい予算のブロックをすべて包含し、順序は窓単位のシャッフルになります)。
- 混合比率: `sum(weights)` ブロックを 1 周期とし、各ソースを `train_source_weights` 個ずつ固定パターンで交互に取り出します。毎回の学習 log にはソース別の累計トークン数 `source_tokens/<name>` が記録されます。いずれかのソースが尽きたときの動作は `source_exhausted` で選び、既定の `error` は学習を停止し、`repeat` は新しい順列でファイルを先頭から読み直します。
- 再開: checkpoint から再開すると `ignore_data_skip` により続きのブロック位置へ直接進み、既読ブロックの再読み込みを行いません。乱数状態は Trainer のデータスキップ時と同じく最初の batch を先読みした後に復元し、data loader の seed 取得順序が変わらないようにしています。各単位のブロック数と設定は `<output_dir>/data_sources` 配下の `data_sources.json` に記録され、異なるソースや設定での再開は拒否されます。
- 通信障害への耐性: ダウンロード失敗時は毎回 log を出しつつ最長 1 時間リトライし、データ待ちが 5 分続くと 5 分おきに警告を出します。記録にはパス文字列のみ保存されるため、再開時に同じファイルを読めるよう `hf://` には commit や revision を固定してください(`hf://datasets/<repo>@<commit>/...`)。
- 多数のソースの混合: `source_download: false` にするとファイルを丸ごと保存せず、単位ごとに必要な Parquet row group だけをネットワーク越しに読むため、100 個規模のソースをディスク容量なしで混ぜられます。各トークン化プロセスは全ソースを開き、現在読んでいるファイルの footer のみ(FineWeb 1 ファイルで解析後約 10 MB)をメモリに保持するため、メモリ使用量はソース数に比例しファイルが進んでも増えません。各ソースが 2 窓分を先読みするため、多数のソースを束ねるときは `source_window_units: 1` に下げてください(メモリ量と初回ブロック生成までの時間は「ソース数 × 窓サイズ」に比例します)。通信エラー時は最長 1 時間リトライします。`research/tools/fineweb_crawls.py` で FineWeb の crawl 別重み付き設定を生成でき、`research/tools/stream_rate.py` で CPU 単体の供給速度を測定できます。
- 特定文書の除外: `source_exclude_ids` に文書 id を 1 行 1 件で並べたテキストファイルを渡すと、Parquet の `id` 列が一致する行をトークン化前に除外します(トークンブロックのディレクトリは `id` 列を持たないため全件読まれます)。ID リストのハッシュを記録して異なるリストでの再開を防ぎ、学習 log に累計一致数 `source_excluded/<name>`(先読み分を含むため、実際に学習へ入るはずだった除外文書数の上限値)を出し、`<output_dir>/data_sources/<name>.excluded.txt` に一致 id を書き出します。`id` 列は文字列型である必要があり、書式が合わない場合(FineWeb は `<urn:uuid:...>`)は 0 件のままになるため、`source_excluded/<name>` で一致状況を確認してください。
- 分散実行: ソースを読むのは rank 0 のみで、各プロセスへは accelerate の `dispatch_batches`(既定 `true`)で配ります。`dispatch_batches: false` および DeepSpeed AutoTP とは併用できません。

どのデータ入力経路でも、学習 log には毎回 `data_wait_share`(step 所要時間のうち学習ループが次 batch を待った割合)が記録されます。CPU が batch を待っている間も GPU はキュー済みカーネルを実行できるため、この値は GPU アイドル時間の上限にあたります。GPU 使用率が高ければ大きな値でも問題ありませんが、GPU が遊んでいるならデータ供給がボトルネックです。

### packing

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/packing-dark.svg">
    <img alt="6、5、4 トークンの 3 つの文書と 1 トークンの padding を 16 トークンの 1 行に詰めた図です。document_ids は各トークンが属する文書(padding は -1)を表し、position_ids は文書ごとに 0 から振り直されます。ブロック対角の attention mask により文書境界をまたぐ参照を防ぎ、各ブロック内は因果的 Transformer(GPT-2)では下三角、双方向 Transformer(BERT)では全面になります。" src="../../_static/brand/diagrams/packing-light.svg" width="830">
  </picture>
</p>

`packing: true` を指定すると、連結トークン列を固定長で切る代わりに文書単位で行へ詰め込み、各トークンが同じ文書内のトークンだけに attention を向けるようにマスクします。trl 1.19 以降(`pip install 'staticlms[packing]'`)と、全層で系列全体に attention を向ける `static_lm` モデル(GPT-2 や BERT など)が必要です。ModernBERT の `local_attention` や `sliding_window` のように局所窓を持つ Transformer は、`sliding_window` が `block_size` 以上であってもトークン化前に拒否されます。その場合は `packing: false` にするか、ModernBERT なら `text_config` で `global_attn_every_n_layers: 1` を指定してください。因果言語モデルと masked language model の両方で利用できます。

```bash
staticlms train examples/config/train/lm_baseline_fineweb_packed.yaml   # FineWeb の因果言語モデル
staticlms train examples/config/train/mlm_static_fineweb_packed.yaml    # FineWeb の masked language model
staticlms train examples/config/train/lm_baseline.yaml --packing true
```

1. 上の手順 2 で各テキストをトークン化したあと、手順 3 の代わりに `trl.data_utils.pack_dataset` が 1,000 テキストの batch ごとに best fit decreasing(BFD)で長さ `block_size` 以下の行へ詰めます。各行は `input_ids` と各テキスト長を並べた `seq_lengths` を持ちます。1 テキストは入力データの 1 行にあたり、FineWeb では 1 文書、WikiText では 1 行(段落や見出し)です。BFD は長いテキストから順に配置するため、`max_train_samples` や `max_eval_samples` で先頭行を切り出すと先頭 batch 内の長いテキストから優先して残ります。
2. 既定の `packing_strategy: bfd_split` は `block_size` を超える長文を長さ `block_size` の断片と末尾の端数に分割し、それぞれ独立したテキストとして詰めます(各断片は位置 0 から始まり前の断片を参照せず、`[CLS]` は最初の断片のみ、`[SEP]` は最後の断片のみに付きます)。`packing_mask_document_starts` が有効なら各断片の先頭トークンも因果 loss の対象外になります。一方 `bfd` は最初の断片だけを残して残りを切り捨てます(trl の `wrapped` は `group_texts` と同じ連結分割であり、`packing: false` に相当します)。実行時には切り捨てトークン数と充填率が log に出ます。FineWeb 学習ファイルの先頭 20,000 文書(`[CLS]`・`[SEP]` 付き、`block_size: 512`)では、`bfd` は 48.1%(13.70M 中 6.58M)を切り捨てて充填率 99.2% だったのに対し、`bfd_split` は全トークンを保持して 26,821 行・充填率 99.7% になりました(packing なしは 26,737 ブロック)。512 トークン超の行がない wikitext-2 validation(`add_special_tokens: false`)ではどちらも切り捨て 0 で充填率 99.6% です。
3. collator は batch 内の最長行に合わせて padding し、行内の何番目のテキストかを表す `(B, T)` 整数 tensor `document_ids`(padding は -1)をモデルに渡します。`StaticLMModel.forward` はモデルの device 上で入力と同じ dtype のまま、テキストごとに 0 から始まる `position_ids` と `(B, 1, T, T)` の加算型 attention mask(参照可が 0、不可がその dtype の最小値)を構築します。attention の向きは単一テキスト入力時と同じで、`text_config` が `is_causal: false` の場合や `is_causal: true` を持つ attention module がない場合(BERT)は双方向、それ以外(GPT-2)は因果方向です。同じ id の連続区間を 1 テキストとみなし、離れた位置に同じ id が再登場すれば別テキストとして扱います(padding も独立した 1 区間になります)。GPT-2 と BERT の `sdpa`・`eager` 両実装で、float32・bf16 autocast・bf16 重みの各条件において、同行の他テキストを書き換えても対象テキストの logits が不変であり単独入力時と一致すること(float32 で差 1e-5 以内)をテストで確認しています。
4. 因果言語モデルのラベルは `input_ids` をもとに、padding 位置と、`packing_mask_document_starts: true`(既定)のときの各テキスト先頭トークンを -100 にマスクします(前のテキストの末尾トークンが無関係な次テキストの先頭を予測させられるのを防ぐためです)。loss は batch 内の採点対象トークン全体の平均となるため、各テキストは採点トークン数で重み付けされます(単独入力時との一致をテストで確認済み)。masked language model では通常時と同様にマスクされ([masked language model](#masked-language-model)を参照)、padding は特殊トークン扱いでマスク対象から除外されます。

文書境界を表す `document_ids` を解釈できるのは `StaticLMModel` のみであり、`attention_mask`・`position_ids`・key と value の cache との併用はエラーになります(`generate` でも未使用引数として拒否されます)。素の transformers モデルへ `document_ids` を直接渡すと未知の引数として警告なしに無視され、別の文書に attention が向いてしまうため、packing 用 collator は `static_lm` モデル専用です。本実装のもとになった [MIREI](https://github.com/iamtatsuki05/MIREI)(MIT License)では、0 に戻る `position_ids` だけを decoder に渡して key と value の cache を切ることで transformers 側に mask を導出させていますが、transformers はモデルが cache を持つと導出を省き(`use_cache` が有効なままだと GPT-2 は学習中も cache を作って別の文書を参照してしまいます)、encoder ではそもそも導出されません。StaticLMs では cache 設定に依存しないよう `document_ids` で境界を明示しています。

collator が 1 batch あたり転送するのは `B x T` 個の整数 id のみです(512 トークン × 128 行で 1.5 MiB、因果モデル用 collator の CPU 1 スレッド処理時間は 9 ms であり、CPU 側で 4D mask を作っていた旧方式では 130 MiB・74 ms でした)。`B x T x T` の mask は forward ごとにモデルの device 上で生成します。collator が `seq_lengths` 列を使うため `staticlms train` は `remove_unused_columns: false` を設定し、log 上のトークン数は padding を除いた実トークン数で集計します([トークン数](#トークン数)を参照)。

packing 有効時の `eval_loss` や `staticlms eval` の `ce` は各文書を位置 0 から文書内文脈のみで採点するため、文書境界をまたいで前文脈も参照する固定長ブロックの `ce` とは直接比較できません。packing したモデル同士で比較してください。`packing: true` の `staticlms eval` は行ごとに採点対象トークンの平均交差エントロピーを求め、その行平均の単純平均と信頼区間を報告します(1 トークン断片のみで採点対象がない行は指標と `num_blocks` から除外されます)。結果 JSON には `packing_strategy` と `packing_mask_document_starts` も記録されます。生成評価や `streaming` とは併用できないため、`examples/config/eval/lm_fineweb.yaml` で評価するときは `--packing true --streaming false` を指定して validation ファイル全体をトークン化してください。

なお packing 有効時の GPU 速度・メモリ使用量、および DDP・DeepSpeed との組み合わせは未計測です。

## masked language model

`mlm: true` を指定すると、因果言語モデルの代わりに masked language model(`static_lm` では `StaticLMForMaskedLM`。[architecture.md](../conceptual/architecture.md#masked-language-model)を参照)を学習します。引数名は transformers の `run_mlm.py` と共通です。

```bash
staticlms train examples/config/train/mlm_static.yaml
staticlms train examples/config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

データブロックの作り方は因果言語モデルと同じで、batch ごとに transformers の `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` がマスク処理を行います。特殊トークン以外のうち `mlm_probability`(既定 0.15)の割合を選び、その 80% を `[MASK]`、10% をランダムなトークンに置換し、残り 10% を元のトークンのまま残します(非選択位置のラベルは -100)。ブロックに `special_tokens_mask` を持たせない代わりに collator が特殊トークン id を直接照会するため、`[CLS]`・`[SEP]`・`[PAD]`・`[UNK]`・`[MASK]` は一切選ばれません(`run_mlm.py` は template が付与した `[CLS]`・`[SEP]` しか印を付けない `special_tokens_mask` を使うため、wikitext-2 validation の 243,578 トークン中 107 個ある `[UNK]` や本文中の `[MASK]` もマスク対象になります)。評価時も含めてブロックを読むたびにマスクを作り直すため、同一 checkpoint を 2 回評価すると値がわずかに変化します。学習時は `StaticLMTrainer` が micro-batch ごとに `(seed, step, micro-batch 番号, データ並列 rank)` から乱数状態を初期化してマスクを作るため、data loader worker 使用時も含めて checkpoint からの再開時に中断なしの場合と同一のマスクが再現されます(決定論的なマスク生成に対応する前のバージョンで保存した masked language model の checkpoint は再開を拒否します)。log に出る `perplexity` はマスク位置の loss の指数であり、因果言語モデルの perplexity とは別物です。また因果言語モデル専用の `staticlms eval` は masked language model の checkpoint を起動時に拒否します。`mlm: true` なしで `mlm_probability` に 0.15 以外を指定するとエラーになります。

`examples/config/train/mlm_static.yaml` は幅 256・1 層の BERT 本体(`examples/config/model/mlm_static.json`)を static な入力埋め込み上で学習する設定で、幅・ブロック長・総トークン数・schedule を `lm_static.yaml` に揃えています。BERT の config では言語モデルと同様に `hidden_dropout_prob` と `attention_probs_dropout_prob` を 0.0 とし(BERT 標準は 0.1)、`type_vocab_size: 1` に設定しています(StaticLMs は `token_type_ids` を渡さないため常に 1 行目の token type 埋め込みが使われ、2 行目以降は学習されないためです)。

モデルの config に `score_masked_only: true`(または `--config_overrides score_masked_only=true`)を指定すると、学習 step ではマスクされた位置だけに対して transform と出力層を計算します。loss と勾配は変わらず、小規模モデルで計算量の大部分を占める出力層を `mlm_probability` 分の位置だけに絞れる設定です。training mode かつ `labels` 指定時の出力 logits が `(N, V)` になり、eval mode(評価や `Trainer.predict`)や `labels` なしの呼び出しでは通常どおり全位置の `(B, T, V)` を返します。

### 文埋め込みモデルとして使う

学習済み masked language model の本体は、[sentence-transformers](https://sbert.net) の文埋め込みモデルとしてそのまま利用できます。`staticlms train` が重みと同じディレクトリに tokenizer を保存し、sentence-transformers の `Transformer` モジュールが `AutoModel` 経由で本体を読み込むため、`import staticlms` を実行するだけで動作します(`trust_remote_code` は不要です)。

```python
import staticlms  # static_lm を Auto クラスに登録する
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# 学習した StaticLMModel を AutoModel で読む。max_seq_length は examples/config/model/mlm_static.json の
# max_position_embeddings。sentence-transformers は最大長をモデルではなく tokenizer から読む。
body = Transformer('outputs/mlm_static', max_seq_length=512)
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(このディレクトリ) で読み直せる
```

`AutoModel` で本体を読む際、transformers は masked language model 用の head(`transform.*`、`lm_head.*`)を想定外の重みとして表示しますが、本体パラメータはすべて読み込まれます。mean pooling は padding を除外し、双方向 Transformer も padding へ attention を向けないため、単独入力でも padding つき batch 入力でも同じ埋め込みベクトルが得られます。sentence-transformers は標準依存に含まれないため別途インストールしてください。6.3.0 で動作確認しており、未導入時は該当テストが skip されます。対照学習による追加学習機能は未搭載です。

学習から埋め込みモデルとしての保存までを行う例は [examples/train_masked_lm.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/train_masked_lm.py)、STS-B での評価例は [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/evaluate_embeddings.py) を参照してください。

### 分類のタスクで fine-tuning する

`StaticLMForSequenceClassification` は学習済み masked language model の本体の上に分類器を載せたクラスです。padding を除くトークンの hidden state 平均(`classifier_pooling: mean`、既定)または先頭トークンの state(`cls`)を取り、dropout(`classifier_dropout`、既定 0.0)と線形層 1 層に入力します。`num_labels` が 1 のときは回帰タスク(STS-B など)として平均二乗誤差を計算し、2 以上のときはクラス分類の cross-entropy を計算します。`AutoModelForSequenceClassification` で masked language model のディレクトリを指定すると本体を読み込み、分類器をランダム初期化します(transformers は `transform.*`・`lm_head.*` を想定外の重み、分類器を新規初期化として表示します)。2 文ペアは tokenizer の連結結果(`[CLS] A [SEP] B [SEP]`)のまま入力してください(`token_type_ids` は使用しません)。

```python
import staticlms  # static_lm を Auto クラスに登録する
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained('outputs/mlm_static', num_labels=2, classifier_dropout=0.1)
tokenizer = AutoTokenizer.from_pretrained('outputs/mlm_static')
batch = tokenizer(['a fine film', 'a dull film'], padding=True, return_tensors='pt')
logits = model(**batch).logits  # (2, 2)。ほかの分類器と同じく transformers.Trainer で学習する
```

### トークンの行を model2vec に書き出す

`to_static_model(tokenizer, normalize=False)` は、任意の `static_lm` モデル(`StaticLMModel`・`StaticLMForCausalLM`・`StaticLMForMaskedLM`)のトークン入力表現を [model2vec](https://github.com/MinishLab/model2vec) の `StaticModel` として書き出します。`StaticModel` は Transformer を使わずトークンベクトルの平均で文を埋め込みます。利用には `model2vec` extra が必要です(`pip install 'staticlms[model2vec]'`)。

```python
import staticlms  # static_lm を Auto クラスに登録する
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

保存済みモデルに対してこの書き出しを行うスクリプトは [examples/export_model2vec.py](https://github.com/iamtatsuki05/StaticLMs/blob/main/examples/export_model2vec.py) にあります。

書き出されるのは入力埋め込み層のみで、出力層(`output_static_table` を含む)は含まれません。model2vec 独自の `config.json` が生成されて元のモデル設定を上書きしてしまうため、必ず専用のサブディレクトリに保存してください。書き出したディレクトリは sentence-transformers でも `StaticEmbedding` モジュール(`normalize=True` の場合は直後に `Normalize` 付き)としてそのまま読み込めます(sentence-transformers 6.3.0・model2vec 0.11.0 で確認済み)。

生成される `StaticModel` は tokenizer の id ごとに 1 行、計 `vocab_size` 行(幅はいずれの `input_embedding` でも Transformer の `hidden_size`)を持ちます。トークン `x` の行は入力埋め込みモジュールに `x` 単独を入れたときの出力ベクトルです([architecture.md](../conceptual/architecture.md#言語モデル)の表を参照)。具体的には `learned` が学習済みベクトル `W_e[x]`、`static` が `P E[x]`、`static_small` が `P [E[x]; S[x]]`、`static_init` が `P E'[x]`(学習後の表に射影 `P` をかけた値)となるため、`static` であっても学習済みの射影が反映された表が出力されます。

位置埋め込み(GPT-2)や位置・token type 埋め込みと LayerNorm(BERT)は入力埋め込みモジュールの後段で加算されるため、書き出される行には位置情報は含まれません。この処理は入力層の行をそのまま取り出すものであり、Transformer 全体の出力から蒸留する model2vec の `distill` とは異なります(`model2vec` 0.11.0 の `distill` extra は transformers 5.4 未満を要求するため StaticLMs とは共存できません)。

## 学習率の scheduler

`lr_scheduler_type` で学習率 schedule を選択します。StaticLMs の既定は WSD(`warmup_stable_decay`)で、Trainer 標準の `linear` とは別の設定です。`lr_scheduler_kwargs` を省略すると、`warmup_steps`(既定 0)の warmup 後に一定値を保ち、終盤 30% の step で 0 まで線形に減衰します。同梱の学習設定では全項目を明示しています。

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # 1 未満の値は max_steps に対する比
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 10,000 step の 30%(0.3 と書いても同じ)。stable は残りの step
  decay_type: linear
  min_lr_ratio: 0.0
```

`num_decay_steps` には step 数の整数、または総学習 step 数に対する比率(1 未満の小数)を指定できます。`decay_type: linear` ではピーク値から最終 step の `min_lr_ratio` × ピーク値まで直線的に下がります。`lr_scheduler_kwargs` で `num_decay_steps` や `decay_type` を省略した場合は staticlms が `num_decay_steps: 0.3` と `decay_type: linear` を補完します(素の transformers では `num_decay_steps` が必須で既定は cosine です)。cosine 減衰にするには `decay_type: cosine` を指定してください(コマンドラインなら `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`)。transformers が提供する `1-sqrt` も選べます。

以前のバージョンの同梱設定では cosine 減衰を使っていました([changelog](https://github.com/iamtatsuki05/StaticLMs/blob/main/CHANGELOG.md)を参照)。当時の設定で学習したモデルや [research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md) に記載された WSD の実測値は cosine 減衰によるものです。

一定区間を持たない通常の transformers 製 scheduler(`cosine`・`linear`・`constant_with_warmup`・`cosine_with_min_lr` など)へ切り替える場合は、WSD 専用の `lr_scheduler_kwargs` を空にします。

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

コマンドラインでは `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'` と渡します。

## optimizer

既定の optimizer は Trainer 標準の AdamW で、bias と LayerNorm の重みには weight decay をかけません。bias 等を含めた全パラメータに weight decay をかける `decay_all_parameters` オプションは `research/` 側の学習スクリプトで用意しています([research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#設定)を参照)。

`use_muon: true` を指定すると 2 つの optimizer を併用します。[Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)(`torch.optim.Muon`)の更新対象は、語彙サイズへの射影を除くすべての `nn.Linear` 重みと GPT-2 の `Conv1D` 重み(attention・MLP の各行列、入力射影、および `learned` と `tied` 以外の `output_embedding` における `lm_head.proj`)です。残りのパラメータ(埋め込み表、語彙射影、出力層の語彙サイズ表 `lm_head.small`・`lm_head.rows_table`、再帰層の重み、bias、LayerNorm 重み)は `optim`(`adamw_torch`・`adamw_torch_fused`・`adafactor`・`sgd` のいずれか)で指定した optimizer が更新します。`muon_learning_rate`(既定 1e-3)と `muon_momentum`(既定 0.95)は `torch.optim.Muon` の既定値に揃えてあり、`weight_decay` は Muon 側の行列ともう一方の decay 対象パラメータの両方に適用されます。Muon は毎 step 行列に `1 - muon_learning_rate x weight_decay` を掛けるため、同じ `weight_decay` 値でも実質的な減衰強度はもう一方の optimizer の `muon_learning_rate / learning_rate` 倍です(`muon_learning_rate: 0.02`・`learning_rate: 1e-3` なら 20 倍)。また torch は層ごとに `sqrt(max(1, 出力次元 / 入力次元))` のスケーリングをかけますが、`muon_learning_rate` と log 出力値はその補正前の基準学習率です。転置形状(入力 × 出力)で重みを持つ GPT-2 の `Conv1D` に対しても、StaticLMs は `nn.Linear` 相当の倍率(MLP 幅 4 倍の既定構成で attention `c_attn` が `sqrt(3)`、`c_proj` が 1、MLP `c_fc` が 2、`c_proj` が 1)を適用します。単一の schedule で両方の学習率を連動して変化させ(`reduce_lr_on_plateau` 使用時のみ `muon_learning_rate` の log が省略されます)、checkpoint には両 optimizer の状態が保存・復元されます。`deepspeed` との併用や、`use_muon` の有無を変更しての checkpoint 再開はできません。

### 部分ごとの学習率

`learning_rate_multipliers` を使うと、モデルの部位ごとに基準学習率への倍率を設定できます(設定ファイルでは `learning_rate_multipliers: {input: 3}`、flag では `--learning_rate_multipliers '{"input": 3}'`)。`static_lm` の部位名は `input`(`model.input_embedding`)、`body`(`model.text_model`)、`output`(`lm_head`、masked language model の `transform`、分類モデルの `classifier`)の 3 つです。入出力の重みを共有(tied)している場合、共有テーブルは `input` に属し、`output` には bias のみが残ります。本体 config に層ごとの種別があるモデルでは `body` 配下に種別名も作られ(lfm2 なら `body.conv` と `body.full_attention`)、各ブロック内の norm や feed-forward を含みます(最終 norm は `body` のみに所属)。複数の指定に該当するパラメータには最も具体的な名前が適用されるため、`{body: 0.5, body.conv: 2}` と書けば conv ブロックは 2 倍、残りの body は 0.5 倍で学習されます。存在しない部位名を指定すると trainer 構築時に有効な名前一覧つきのエラーになります。

倍率はパラメータ group のピーク学習率に直接掛かるため、あらゆる schedule(`cosine_with_min_lr` の下限や `warmup_stable_decay` の減衰区間を含む)、weight decay 有無による group 分割、`use_muon`(対象部位の行列が `muon_learning_rate` × 倍率で更新される)とそのまま組み合わせられます。log に記録される `learning_rate` と `muon_learning_rate` は倍率適用前の基準値です。group 構成と順序はモデルと倍率のみで決まるため checkpoint 再開時も同じ group が復元され、学習率は checkpoint 側の値を引き継ぎます。`optim` は `adamw_torch`・`adamw_torch_fused`・`adafactor`・`sgd` のいずれかを指定してください。

部位名は各モデルクラスの `components` 辞書(部位名から module パスへの対応)で定義され、層種別は `staticlms.models.static_lm.modeling_static_lm.BODY_LAYER_KINDS` の登録名、backbone クラスの `layer_kinds_attr`(例: `MixerBody.layer_kinds_attr = 'mixers'`)、または config の `layer_types` の順で取得します。

## GPU を待つ step

通常の学習では、GPU が現在の step を実行している間に CPU が次の step のカーネルを先行してキューに積む仕組みです。しかし step 内で GPU 上の値を CPU 側へ読み出すと、そこで GPU の完了待ちが生じます。同梱の学習設定では毎 step で GPU 読み出しを行う Trainer の次の 2 項目を無効にしています。

- `logging_nan_inf_filter`: 毎 step の loss が NaN や inf でないか検査します(既定は Trainer と同じ `true`、同梱の学習設定は `false`)。`false` にすると、NaN や無限大が発生したときは次の log 出力タイミングで停止します([NaN や無限大の loss で学習が止まる](#nan-や無限大の-loss-で学習が止まる)を参照)。
- `include_num_input_tokens_seen`: batch ごとに `.item()` を呼んでトークン数を数えます(Trainer の既定は `no`)。StaticLMs は代わりに device 上の tensor へ累積し、log 出力時と checkpoint 保存時だけ読み出して同じ項目名で記録します([トークン数](#トークン数)を参照)。

RTX 3090 上で交互に 3 回ずつ測定した結果では、両方有効の 442.5k トークン/秒に対して両方無効では 450.6k トークン/秒(+1.8%)となり、loss と重みはビット単位で一致しました。Trainer 本来の挙動に戻したい場合は `logging_nan_inf_filter: true` または `include_num_input_tokens_seen: true` を指定してください。

## batch size とメモリ

以下のうち最初の 2 つは Trainer 標準の機能(StaticLMs 側でモデルの checkpointing 対応を実装)、3 つ目は StaticLMs 固有の引数です。

- `gradient_accumulation_steps: k` は、`per_device_train_batch_size` ブロックの micro-batch を `k` 回計算してから optimizer を 1 step 更新します。ブロック長が揃っており micro-batch ごとの loss が `k` で割られるため、サイズ `B/4` を 4 回累積した勾配はサイズ `B` を 1 回で計算した勾配と一致します(SGD によるテストで重み差 1e-7 以内を確認)。`max_steps`・`logging_steps`・`save_steps`・scheduler の step 数はすべて optimizer の更新回数で数えます。
- `activation_checkpointing: true`(transformers 5 での名称であり `gradient_checkpointing` は非推奨の別名)は、Transformer 各層の activation を保存せず backward 時に再計算します(loss と勾配の一致をテストで確認済み)。`activation_checkpointing_kwargs: {every_n_layers: 2}` を渡すと 1 層おきに再計算し、全層再計算時の半分強(CPU 上の 4 x 256 および 8 x 512 実測で 0.55)のメモリを削減できます。対象は Transformer 層のみであり、小規模モデルで backward メモリの大半を占める出力層の語彙 logits は loss 計算に全体が必要なため削減されません。語彙 logits は 1 トークン・1 語彙あたり約 4 byte を要し、たとえば 512 トークン × 8 ブロック・語彙 29,528 なら約 484 MB になります。
- `global_batch_size: N` は `per_device_train_batch_size` の代わりに全プロセス合計での 1 step あたりブロック数を固定し、`per_device_train_batch_size = N / (データ並列のプロセス数 x gradient_accumulation_steps)` を自動算出します。割り切れない場合や `per_device_train_batch_size` を既定(8)から変えた場合はエラーになります([distributed.md](distributed.md)を参照)。また `accelerator_config.split_batches: true` は `per_device_train_batch_size` をプロセスあたりの読み込み数とみなす `global_batch_size` や各種 log 指標(`batch_size`・`consumed_samples`・`samples_per_second`)と前提が食い違うため、常に拒否されます。

optimizer 1 step あたりのトークン数は `per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps x block_size`(`global_batch_size` 指定時は `global_batch_size x block_size`)です。データ並列のプロセス数は異なる batch を読むプロセス数であり、通常の単一実行では 1、`torchrun` や `accelerate launch` では起動プロセス数(world size)になります。GPU 1 枚で同梱設定と同じ 32,768 トークン/step を保ちつつメモリ使用量を抑えるには、`per_device_train_batch_size: 16`(または `global_batch_size: 64`)と `gradient_accumulation_steps: 4` を組み合わせてください。

## 精度

`bf16: true` では forward を bf16 autocast 下で実行しつつ、重み・optimizer 状態・loss 計算(float32 logits から算出)は float32 に保ちます。accelerate が返り値の全 tensor を float32 に変換するオーバーヘッドを避けるため、学習時の forward は `return_logits=False` で loss のみを返し、評価時と生成時のみ logits を返します。なお `deepspeed` で同梱の `ds_config` を使う場合は DeepSpeed 独自の bf16 モードが有効になり、モデル全体が bfloat16 に変換されます([distributed.md](distributed.md#deepspeed)を参照)。

## attention の kernel

attention 計算には PyTorch の `scaled_dot_product_attention`(SDPA)を使います。GPU の bf16 実行で SDPA が高速な flash kernel を選ぶのは明示的な mask を渡さない場合だけです。padding も cache も packing もない固定長ブロックの学習では decoder は `is_causal=True` のみ、encoder は引数なしで足りるため、既定の `sdpa` 指定時には StaticLMs が `staticlms_sdpa`(該当条件の batch で mask を省略する SDPA 実装)を割り当てています。素の `sdpa` は `torch_compile: true` 下で packing の有無を判定できず因果 mask を生成してしまい、memory-efficient kernel に切り替わってしまいます(同じ理由で masked language model 用の `staticlms.data_collator.BlockMaskedLMCollator` も全要素 1 の `attention_mask` を外します)。一方、padding・packing・cache を含む batch や局所窓を持つモデル(`sliding_window` や、`full_attention`・`conv` 以外の `layer_types`)では mask を維持します。計算される logits と勾配は mask ありの経路と一致し、float32 の 50 step で差 1e-6 以内、bf16 では丸め方の違いで 200 step 後に千分の数ほど前後します。RTX PRO 6000 Blackwell 1 枚(bf16、`torch_compile: true`、512 トークン × 128 ブロック、交互 3 回測定の中央値)では、幅 128・320・768(2・5・12 層)の Llama 型で step 時間が 4.6%・9.7%・13.1%、LFM2 型で 2.4%・7.8%・5.7% 短縮され、peak メモリ差は 0.06 GiB 以内でした。学習開始時には `attention: {'attn_implementation': ..., 'full_blocks_without_mask': ...}` が log に出力されます(W&B 利用時は run config の `staticlm_attention` にも記録)。実際に呼ばれた kernel は `torch.profiler` の CUDA activities で確認でき、flash 経路なら `aten::_scaled_dot_product_flash_attention`、memory-efficient 経路なら `aten::_scaled_dot_product_efficient_attention` が記録されます。

### FlashAttention 2

PyTorch 同梱の SDPA flash kernel は内部で FlashAttention 2 を実行しているため(torch 2.15 の `torch/include/ATen/native/transformers/cuda/flash_attn/flash_api.h`、profile 名 `pytorch_flash::flash_fwd_kernel`)、既定の `sdpa` のままで追加パッケージなしに FlashAttention 2 が使われます。外部の `flash-attn` パッケージを transformers 経由で直接使いたい場合は、`attn_implementation: flash_attention_2` を設定ファイルまたは `StaticLMForCausalLM.from_pretrained(path, attn_implementation='flash_attention_2')` で指定してください。パッケージ未導入時(パッケージ名と `flash-attn` extra を案内)、非対応モデル(`research/` の recurrent body や mixer body など独自 attention を持つモデル)、および packing 行や 4D attention mask 使用時には、別の実装へ自動フォールバックせずエラーで停止します(packing と 4D mask には `sdpa` または `eager` を使用してください)。対応ボディは Llama・LFM2・GPT-2・EuroBERT・ModernBERT・BERT で、精度は bf16 または fp16 専用です(`bf16: true` を指定)。`flash-attn` は全環境分のビルド済み wheel がないため、`pip install 'staticlms[flash-attn]' --no-build-isolation` で `nvcc` を使って環境に合わせてビルドします(torch 2.15・CUDA 13.2 環境での 2.8.3.post2 は C++20 指定も要し、head dim 64 カーネルだけで 4 コア 27 分を要しました)。文脈長 2,048・32 系列/step・幅 128/320/768(2/5/12 層)の Llama 型ボディ(`bf16`・`torch_compile: true`・交互 3 回の中央値)では、`sdpa` に対する step 時間の短縮は A100 PCIe 40GB で 0.9%・0.5%・1.8%、RTX PRO 6000 Blackwell で 0.2%・0.5%・0.6%、peak メモリは同等で、200 step での平均 loss 差も勾配累積 2 分割時と同程度以下の 0.002〜0.003 でした(同じ FlashAttention 2 カーネルと tile 形状が使われ、float32 非対応のため float32 比較は不可)。改善幅が最大 2% 未満であり環境ごとのビルドも必要なため、既定値は `sdpa` としています。

## log する指標

`logging_steps` ごとに、`StaticLMTrainer.log` は Trainer 標準の `loss`・`grad_norm`・`learning_rate` に次の指標を追加してから `log_history` と `report_to` の各 integration へ渡します。そのためすべての integration に同じ項目名で記録されます。

| 名前 | 意味 |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | 学習対象の全パラメータの L2 ノルム(固定された静的テーブルは除外) |
| `batch_size` | データ並列の全プロセス合計での optimizer 1 step あたりのブロック数 |
| `consumed_samples` | 学習済みブロック数の累計(`global_step x batch_size`)。batch サイズ・勾配累積数・プロセス数を変えて再開した後は不正確になる |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | Adam 状態を持つ全パラメータに対する 12 個の統計値。二次モーメント(`exp_avg_sq`)・その平方根・一次モーメント(`exp_avg`)・重みのそれぞれについて L2 ノルム・L1 ノルム・最大絶対値を集計(llm-jp 版 Megatron-LM の `optimizer/...` と同形式で、W&B 上は `train/optimizer/...`)。Adam 状態を持たないパラメータは除外され、DeepSpeed ZeRO 下では自プロセス保持分のみを対象とする |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | `use_muon` 有効時のみ。Muon の momentum buffer と更新対象行列に対する L2・L1・最大絶対値(このとき上の Adam 系統計はもう一方の optimizer が担当するパラメータのみを集計) |
| `muon_learning_rate` | `use_muon` 有効時のみ。同 step における Muon の基準学習率(層ごとの `sqrt(max(1, 出力数 / 入力数))` 補正前の値) |
| `seconds_per_step` | 直近の log 区間における optimizer 1 step あたりの実時間。データ読み込み時間を含み、評価・checkpoint 保存・起動処理・再開時の既読 batch スキップ(および初回 step のデータ読み込み)は含まない |
| `samples_per_second` | 直近区間における全プロセス合計の毎秒処理ブロック数(`batch_size / seconds_per_step`) |
| `tokens_per_second` | 直近区間における全プロセス合計の毎秒入力トークン数(`num_input_tokens_seen` と同じ基準) |
| `num_input_tokens_seen` | 学習済み入力トークン数の累計。評価時や最終 log を含む全 log に付与される([トークン数](#トークン数)を参照) |
| `max_memory_allocated_gib` | 前回 log 以降における自プロセス GPU の `torch.cuda.max_memory_allocated` 最大値(CPU 実行時は出力なし) |
| `eval_perplexity` | `exp(eval_loss)`。評価実行時に毎回記録 |

Trainer 標準の `train_tokens_per_second` が起動時からの通算平均であるのに対し、`samples_per_second` と `tokens_per_second` は直近の log 区間ごとの速度を表します。

### トークン数

StaticLMs は各 batch の入力トークンのうち padding を除いた実トークン数を数えます。`attention_mask` で除外された位置や packing 行(`packing: true`、[packing](#packing)を参照)の末尾 padding を除き、どちらも持たない固定長ブロックは全トークンが対象です。したがって満杯のブロック batch では `global_step x batch_size x block_size` に一致し、epoch 末尾の端数 batch や任意の可変長 `datasets` でも正確なトークン数が得られます。

micro-batch ごとのトークン数は device 上の tensor に加算するだけにとどめ、step ごとの CPU 読み出しは行いません。log 出力時と checkpoint 保存直前にのみ値を読み出して `state.num_input_tokens_seen` に加算しカウンタを 0 に戻すため、log と `trainer_state.json` の値が一致し、再開時も続きから集計されます。DDP や DeepSpeed ZeRO では各プロセスのカウントを 1 回の all-reduce で合算し、transformers と同じくテンソル並列・コンテキスト並列・系列並列のサイズで割った値です。各 step のトークン数は optimizer 更新完了後に確定するため、step 途中で保存された checkpoint(`enable_jit_checkpoint`)には未完了 step 分は含まれず、再開後の再実行時に計上されます。カウンタ読み出しは集団通信を伴うため、独自コードから `trainer.log` を呼ぶ場合は必ず全プロセスで同時に呼んでください。

Trainer 標準のカウント方式(micro-batch ごとに `.item()` を呼んで GPU 待ちが発生する方式。[GPU を待つ step](#gpu-を待つ-step)を参照)に戻すには、`include_num_input_tokens_seen: true`(padding も計上)または `non_padding` を指定します。packing 行には `attention_mask` がないため、`non_padding` は `[PAD]` 以外の id を数える仕様です(potion のように id 0 を持つ `[PAD]` が本文中になければ実トークン数と一致)。これらを指定した場合は StaticLMs 側のカウントを止め、Trainer の `num_input_tokens_seen`・`train_runtime`・`train_tokens_per_second` を記録し、区間ごとの `tokens_per_second` も Trainer 側のカウントから算出します。

### NaN や無限大の loss で学習が止まる

同梱の学習設定のように `logging_nan_inf_filter: false` にしている場合(既定値は Trainer と同じ `true`)、いずれかの step で loss が NaN または無限大になるとその区間の平均 `loss` も NaN または無限大になり、`StaticLMTrainer.log` が `log_history` と各 tracker に記録した直後に `RuntimeError` を送出します。同梱設定のように `save_steps` を `logging_steps` と揃えておけば、壊れた checkpoint を書く前に停止するため、`save_total_limit` によって直前の正常な checkpoint が消されるのを防げます。ただし `save_steps` が `logging_steps` の倍数でない場合や、`max_steps` が `logging_steps` の倍数でないときの最終区間では、log 間に NaN 重みの checkpoint が保存されることがあります(最終区間で NaN が出た場合は最終 `train_loss` の記録時に停止し、最終モデルの書き出しは行われません)。fp16 の loss scaler を使わない限り 1 度でも NaN 更新が入ると重みは回復しないため、直前の正常な checkpoint から `learning_rate` を下げるなどして再開してください。

この検査は `logging_steps` ごとに Trainer が集計済みの loss を確認するだけなので追加の GPU 待ちは生じません。発散しかけていても有限値にとどまっている loss は検知しないため、`loss`・`grad_norm`・`optimizer/*` ノルムを監視してください。

既定の `logging_nan_inf_filter: true` では、Trainer が NaN や無限大の step loss を同一区間内の直前までの平均値で置き換えて `max_steps` まで走り切り、評価時も異常ブロックを `eval_loss` から除外します(重みが NaN に壊れると以降は全 step が NaN になり、log 上の `loss` が `0.0`・`perplexity` が 1.0 となる一方で `grad_norm` が NaN になります)。fp16 学習で loss scaler による異常 step のスキップを期待する場合は `true` を使ってください。

## 保存と共有

`staticlms train` は学習完了後に `output_dir` 直下(`checkpoint-*` と同じ階層)へ `config.json`・`generation_config.json`・`model.safetensors`・tokenizer・model card(`README.md`)を保存します。`push_to_hub: true` を指定すると学習終了時にこのディレクトリを `hub_model_id` へアップロードします。

- 学習時には tokenizer の pad token(potion では `[PAD]`、id 0)を Transformer の config と `generation_config.json` に書き込むため、`generate` や `pipeline` がそのまま参照でき整合警告も出ません。またデータの各テキストが終端トークンで終わる因果言語モデル([テキストの終わり](#テキストの終わり))では、その id(potion では `[SEP]`、id 3)を `generation_config.eos_token_id` に記録して `generate` が文末で止まるようにします(`add_special_tokens: false` かつ `append_eos_token` なしの場合は書き込まず、tokenizer に EOS があれば Trainer 標準の処理で設定されます)。
- StaticLMs の全モデルで `save_pretrained` は `checkpoint-*` 以外への保存時に基本の `README.md` を生成し、`staticlms train` や `Trainer.push_to_hub` が呼ぶ `StaticLMTrainer.create_model_card` は学習条件(学習率・batch サイズ・step 数・optimizer・schedule・`bf16`)と最終 loss(`load_best_model_at_end` 時は最良 step の評価値)入りの model card を生成します。自動生成された card は先頭に専用の HTML コメントを持ち、StaticLMs が上書きするのはこのコメントがある card のみです。コメントを消すか独自の `README.md` を置けば、ローカル保存の `save_pretrained`(`push_to_hub=False`)でも Trainer(再開時を含む)でも上書きされません。なお学習済みモデルを読み込んで同じディレクトリへ `save_pretrained` し直すと、学習記録のない基本 card に置き換わります。
- card 内のコード例には `hub_model_id` 指定時はその名前、未指定時はプレースホルダ `<hub id or directory>` が入り、タイトルには対象ディレクトリ末尾の名前が使われます。ローカルファイルパスは一切出力されず、ローカルのデータセットや静的モデルは metadata から省かれ、ローカルの埋め込み表は SHA-256 のみで記録されます。
- card の metadata には `library_name: staticlms`、タスク種別(`pipeline_tag`: `text-generation`・`fill-mask`・`text-classification`・`feature-extraction`)、Hub 由来の埋め込み表なら `base_model` が入り、パラメータ数は学習対象数(`num_parameters()`)と重みファイル総要素数(固定された静的テーブルを含み、Hub 上のモデルサイズ表示に使われる値)の 2 通りを記載します。
- `library_name: staticlms` により Hub 上では次の 3 点が変わります。1 つ目に Hub の対応ライブラリ一覧へ `staticlms` が登録されるまではモデルページに "Use this model" ボタンが出ません。2 つ目にタスク省略の `pipeline(model=id)` は `"This model is meant to be used with staticlms"` で止まりますが、`pipeline('text-generation', model=id)` のようにタスクを指定すれば動作します。3 つ目に transformers で読み込む前に `import staticlms` が必要になるため、card 冒頭のコード例には `pip install` と `import staticlms` を記載しています。ダウンロード数は通常の transformers モデルと同じく `config.json` の取得数で集計されます。
- Trainer による push(終了時の `push_to_hub`、および `hub_strategy` の `every_save`・`checkpoint`・`all_checkpoints`)は、`output_dir` から `checkpoint-*`・`_` 始まりの項目・`runs/`・`wandb/`(`.wandb/` を含む)・`training_args.bin` を除いたファイルをアップロードします(除外ファイルもローカルディスクには残ります)。アップロードされた checkpoint からも `training_args.bin` なしでそのまま再開可能です。`runs/` はホスト名をパスに含む TensorBoard の既定ディレクトリ(`TENSORBOARD_LOGGING_DIR` で `output_dir` 内の別パスに変えた場合はアップロード対象)、`wandb/` は作業ディレクトリや `WANDB_DIR` が重なったときに作られる W&B ディレクトリ([実験の追跡](tracking.md)を参照)です。`training_args.bin` には指定したままの `output_dir` 文字列や `--hub_token` が残るため除外されます。また `checkpoint` や `all_checkpoints` で `metric_for_best_model` を使う場合、`trainer_state.json` の `best_model_checkpoint` に指定どおりの `output_dir` パスが記録されるため、`output_dir` は相対 path にし、認証 token は環境変数 `HF_TOKEN` で渡してください(transformers 5.24 で同梱設定を実行した際、残る直下ファイルにホスト名・ユーザー名・ホームディレクトリが含まれないことを確認済み)。log や `training_args.bin` を公開したい場合は `HfApi().upload_folder(repo_id=..., folder_path='out/runs', path_in_repo='runs')` などで個別にアップロードしてください。
- Hub への push はファイルの追加・上書きのみを行い削除はしないため、過去の push で上がった `runs/`・`wandb/`・`training_args.bin` はリポジトリに残ります。既定 branch の最新 revision(別 branch は `revision` を指定)から消すには `HfApi().delete_files(repo_id=..., delete_patterns=['runs/*', 'wandb/*', '.wandb/*', '*training_args.bin'])` を実行し、過去 commit の履歴からも消す必要がある場合は `HfApi().super_squash_history(repo_id=...)`(全履歴を 1 commit に統合、取り消し不可)を実行してください。
- `model.push_to_hub(repo_id)` や `model.save_pretrained(directory, push_to_hub=True, repo_id=...)` は既定 branch に `README.md` がないリポジトリに対してのみ基本 card(tags 付き)をアップロードします(別の `revision` へ push する場合も確認対象は既定 branch の `README.md` です)。すでに card(Trainer 製や手書きを問わず)がある場合は本文を残して tag だけを追記します。なお `save_pretrained(directory, push_to_hub=True, ...)` の実行後は、リモートの card 有無にかかわらず手元の `directory/README.md` がアップロードされた(またはリモート側の)card で置き換わり、独自の `README.md` を置いていても上書きされます。基本 card で作り直したい場合は push 前にリポジトリ側の `README.md` を削除してください。
- Trainer による push はリポジトリの既定 branch に card がない場合または StaticLMs 自動生成コメント付きの card がある場合のみ新しい Trainer card で更新し(基本 card や前回 run の card を今回の学習結果で更新し、card をアップロードしうる各 push の直前に既定 branch の card を再確認します)、コメントのない手書き card がある場合は全 push で `README.md` をスキップして log に 1 回記録します(オフライン等で確認できない場合も警告を出してスキップし学習を継続します)。この 2 つの経路を合わせると、リモートの手書き card が上書きされることはなく、StaticLMs の自動生成 card はより情報量の多い Trainer card によってのみ更新されます。

## 任意の step で保存する

`save_strategy: steps` では一定間隔 `save_steps` ごとにしか保存されません。学習序盤に対数間隔で保存するなど任意の step を指定したい場合は、独自の `TrainerCallback` で `control.should_save` を設定してください(追加した callback は Trainer 標準の判定の後に呼ばれるため上書きできます)。序盤の checkpoint が消えないよう `save_total_limit`(同梱設定では `1`)も増やしておきます。

```python
from transformers import TrainerCallback

from staticlms.cli.arguments import parse_arguments
from staticlms.cli.train import build_trainer


class SaveAtSteps(TrainerCallback):
    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = state.global_step in self.steps or state.global_step == state.max_steps


trainer = build_trainer(parse_arguments(['examples/config/train/lm_static.yaml', '--save_total_limit', '100']))
trainer.add_callback(SaveAtSteps([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
trainer.train()
```

## 評価

`staticlms eval` はモデルと同じディレクトリに保存された tokenizer を使って `staticlms train` と同じ手順でブロックを切り出し([データ](#データ)を参照)、validation split の先頭 `max_eval_samples` 個(未指定時は全ブロック、`examples/config/eval/lm.yaml` では最大 480 個)を採点します。学習時の `block_size` と `add_special_tokens` はモデル側に保存されないため、評価設定でも学習時と同じ値を明示してください(`add_special_tokens` は常に明示し、`block_size` はモデルの `max_position_embeddings` から変えたときに指定します)。たとえば `examples/config/train/lm_baseline.yaml` のモデルは `examples/config/eval/lm.yaml` で、`examples/config/train/lm_baseline_fineweb.yaml` のモデルは `examples/config/eval/lm_fineweb.yaml` で評価します。各指標はブロック単位で計算し、全ブロックの平均値と 95% bootstrap 信頼区間(`seed` で初期化した NumPy の乱数でブロックを `bootstrap_samples` 回 resample した平均の 2.5 および 97.5 percentile、`numpy.percentile`)を出力します。

| 指標 | 意味 |
|---|---|
| `ce` | トークンあたりの平均 cross-entropy(単位: nats) |

因果言語モデルでは長さ `block_size`(既定は `max_position_embeddings`)のブロックに対して `ce` を計算します。`static_lm` では `logits[:, t]` が次トークン `t + 1` を予測するため、各ブロック先頭のトークンは採点対象外です。`examples/config/eval/lm.yaml` は WikiText-103 の validation split(512 トークンのブロック計 465 個)を batch サイズ 16・`max_eval_samples: 480` で全件採点します。`research/` の研究用モデルの評価指標については [research/README_JA.md](https://github.com/iamtatsuki05/StaticLMs/blob/main/research/README_JA.md#設定) を参照してください。

### 生成の質

`evaluator_name_or_path` に別途学習した評価用の `static_lm` モデルを指定すると、`staticlms eval` は各ブロックから続きのテキストを生成して評価用モデルで採点します。各ブロックの先頭 `prefix_length` トークンを prompt とし、評価対象モデルが生成するのは続く `max_new_tokens` トークンです。ブロック内の正解テキストは次の文書へまたがって続くことがあるため、生成時も checkpoint の `eos_token_id`(`add_special_tokens: true` で学習した場合は `[SEP]`)では停止せず、すべてのサンプルをちょうど `max_new_tokens` トークン生成します。`examples/config/eval/lm_generation.yaml` では 256 ブロックに対し、256 トークンの prompt から 64 トークンを生成します。

| 指標 | 意味 |
|---|---|
| `<label>/nll` | 生成された新トークンに対する評価用モデルの平均 CE。反復表現でも値が下がるため `distinct` と併せて確認する |
| `<label>/distinct` | 生成された新トークン中に占める異なりトークンの割合 |
| `<label>/match_gold` | 生成された新トークンが同じ位置の正解トークンと一致した割合 |

`<label>` にはブロック内の正解の続きを表す `gold`(`nll` と `distinct` のみ出力)と、`temperatures` の各温度 `T` でサンプリングした `sample_t<T>` が入ります。`bf16: true` 指定時でも評価用モデルによる採点は常に float32 で実行され、`distinct` を含むすべての指標にブロック単位の bootstrap 信頼区間が付きます。`temperatures` には重複のない正の値を指定してください。

### 生成の backend で採点する

`backend: torch` または `backend: onnx` を指定すると、`StaticLMGenerator` と同じ CPU 上の cache 付き 1 トークン逐次実行でブロックを採点し、`ce` に加えて batch あたり 1 decode step の所要時間 `decode_step_ms`(batch 単位の平均と信頼区間)を記録します。ONNX 用の各種設定も引数で渡せます([コマンドラインで backend を測る](generation.md#コマンドラインで-backend-を測る)を参照)。

### 結果の JSON

```json
{
  "model_name_or_path": "outputs/lm_baseline",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "validation_file": null,
  "num_blocks": 465,
  "block_size": 512,
  "device": "NVIDIA A100-SXM4-40GB",
  "staticlm_version": "0.1.0",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35}
  }
}
```

`metrics` 内の全指標は `mean`・`ci_low`・`ci_high` の 3 項目を持ちます(上の数値は出力例です)。`validation_blocks` 使用時は `validation_file` の直後に `validation_blocks` が追加され、`backend` 使用時は `metrics` の後ろに `backend`・`backend_settings`(指定した設定値)・`backend_batch_size`・`backend_num_threads` が追加されます。JSON の型定義は `staticlms.evaluation.EvaluationResult`(`EvaluationResult.model_json_schema()`)です。

### Python から評価する

`staticlms.evaluation.evaluate_language_model(model, blocks)` を使うと、`input_ids` を持つ行データ(dict の list または `datasets.Dataset`)に対して Python から直接モデルを評価し、同じ `EvaluationResult` を取得できます(コマンドライン用のデータ指定項目 `dataset_name`・`dataset_config_name`・`validation_file`・`validation_blocks`・`packing_strategy` は含まれません)。次のコードは `examples/config/eval/lm.yaml` と同じブロックを評価する例です。

```python
from itertools import chain

from transformers import AutoTokenizer

from staticlms import StaticLMForCausalLM
from staticlms.data import DataArguments, first_blocks, load_raw_dataset, tokenize_into_blocks
from staticlms.data_collator import PackedCausalLMCollator
from staticlms.evaluation import causal_lm_metrics, distinct_ratio, evaluate_language_model

model = StaticLMForCausalLM.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
data_args = DataArguments(
    dataset_name='Salesforce/wikitext', dataset_config_name='wikitext-103-raw-v1', add_special_tokens=False
)
raw = load_raw_dataset(data_args, 'validation')
blocks = first_blocks(tokenize_into_blocks(raw, tokenizer, 512, data_args), 480)
result = evaluate_language_model(model, blocks)
print(result.metrics['ce'])  # {'mean': ..., 'ci_low': ..., 'ci_high': ...}


# 指標を足すには、(名前, ブロックごとの値) の組を yield する。ここでは CE と並べる。
def ce_and_distinct(input_ids):
    return chain(causal_lm_metrics(model, input_ids), [('distinct', distinct_ratio(input_ids))])


result = evaluate_language_model(model, blocks, metrics=ce_and_distinct)

# packing した行には、行の中のテキストの境目を付ける collator が要る。
packed_args = DataArguments(
    dataset_name='Salesforce/wikitext',
    dataset_config_name='wikitext-103-raw-v1',
    add_special_tokens=False,
    packing=True,
)
rows = tokenize_into_blocks(load_raw_dataset(packed_args, 'validation'), tokenizer, 512, packed_args)
result = evaluate_language_model(model, rows, data_collator=PackedCausalLMCollator(tokenizer))
```

固定長ブロックはすべて同じ長さに揃え、packing 行を評価するときは `data_collator=PackedCausalLMCollator(tokenizer)` を必ず渡してください。同一デバイス・同一モデル・同一ブロックに対し `staticlms eval` と同じ `seed`(`staticlms eval` の既定は 42、この関数の既定は 0)を渡せば出力値が一致します。CUDA 上で `bf16: true` の結果と合わせるには呼び出しを `torch.autocast(dtype=torch.bfloat16)` で囲んでください。なお packing 行では `staticlms eval` が設定上の `block_size` を記録するのに対し、この関数は評価した最長行の長さを `block_size` に記録します。
