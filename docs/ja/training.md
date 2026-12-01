# 学習と評価

## 学習のループ

学習には `transformers.Trainer` を使い、staticlm 独自のループは持ちません。checkpoint、再開、logging(`report_to`)、seed、評価の間隔、bf16 の混合精度は Trainer の機能です。`report_to: wandb` や `report_to: tensorboard` を使う場合は、extra の `tracking` を入れてください(`pip install 'staticlm[tracking]'`)。[tracking.md](tracking.md) を参照。`StaticLMTrainer` が変えるのは次の点です。

- `create_scheduler`: `custom_lr_scheduler` で指定した scheduler を `staticlm.train.schedulers.CUSTOM_SCHEDULERS` から作る(今は `prelim_cosine` だけ)。
- `get_decay_parameter_names`: `decay_all_parameters: true` のとき、すべてのパラメータを返す。
- `log`: 各 log に throughput、入力トークン数、パラメータのノルム、perplexity、GPU メモリを足し、log する学習の loss が NaN か無限大なら例外を投げる。`log_spaced_saves: true` のときは対数間隔の step で checkpoint を保存する。また `staticlm-train` は、与えられた引数、`run_meta.json`、`progress.jsonl` を `<output_dir>/_staticlm/` に書く。[records.md](records.md) を参照。

学習データは、`train_file` の一様にランダムな位置(重複あり)から切り出した `block_size` トークン(既定ではモデルの `max_position_embeddings`)の窓の、終わりのない列です。開始位置は、`[seed, worker の番号]` を seed にした NumPy の乱数で決めます。seed の違う run どうしで、worker の乱数列が重なることはありません。`train_windows: epoch` にすると、代わりに `train_file` の重なりのない窓を、1 周ごとに新しいランダムな順で読みます。transformers の `run_clm.py` が block を読むのと同じです。dataloader の worker が 0 か 1 のときは、すべての窓を 1 回読み終えるまで同じトークンを 2 回読みません。worker が `W` 個のときは、worker ごとの周の境目が最大で `batch の大きさ x (W - 1)` 窓ほどずれます。1 周は `train_file のトークン数 / block_size`(切り捨て)個の窓で、log される `consumed_samples` をそれで割ると epoch 数になります。どちらの列にも終わりがないので `max_steps` の指定が必要です。optimizer の 1 step で見るトークン数は `per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps x block_size` で、同梱の設定を GPU 1 枚で動かすと 32,768 です([batch size とメモリ](#batch-size-とメモリ) を参照)。GPU が複数のときは、各プロセスが別々の列を引くのではなく、1 本の列を分け合います。[distributed.md](distributed.md) を参照。

## masked language model

`mlm: true` にすると、因果言語モデルの代わりに、config の masked language model(`static_lm` では `StaticLMForMaskedLM`。[architecture.md](architecture.md#masked-language-model))を学習します。引数の名前は transformers の `run_mlm.py` と同じです。

```bash
staticlm-train config/train/mlm_static.yaml
staticlm-train config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

窓は言語モデルと同じです。transformers の `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` が batch ごとにマスクします。トークンの `mlm_probability`(既定 0.15)を選び、選んだもののうち 80% を `[MASK]` に、10% をランダムなトークンに置き換え、10% はそのまま残します。選ばなかった位置のラベルは -100 です。窓には `special_tokens_mask` がないので、collator はどの id が特殊トークンかを tokenizer に問い合わせ、`[CLS]`、`[SEP]`、`[PAD]`、`[UNK]`、`[MASK]` を選びません。マスクは窓を読むたびに引き直すので(評価でも同じ)、同じ checkpoint を 2 回評価すると値が少し変わります。log される `perplexity` はマスクしたトークンの loss の指数で、言語モデルの perplexity ではありません。因果言語モデルを採点する `staticlm-eval` は、masked language model の checkpoint を指標の計算前に拒否します。`mlm: true` なしで `mlm_probability` に 0.15 以外を指定するとエラーになります。masked language model のない `rescan` と `span_lm` で `mlm: true` を指定してもエラーです。

`config/train/mlm_static.yaml` は、幅 256 の BERT の層 1 つ(`config/model/mlm_static.json`)を static な入力で学習します。幅、窓、トークン数、schedule は `lm_static.yaml` と同じです。BERT の config には、言語モデルと同じく `hidden_dropout_prob` と `attention_probs_dropout_prob` を 0.0 と書き(BERT の既定値は 0.1)、`type_vocab_size: 1` にしています。staticlm は `token_type_ids` を読まないので、BERT はどの位置にも 1 行目の token type を足し、2 行目は学習されないからです。

### 文埋め込みモデルとして使う

学習した masked language model の本体は、[sentence-transformers](https://sbert.net) の文埋め込みモデルとして使えます。`staticlm-train` は tokenizer を重みと同じディレクトリに保存し、sentence-transformers の `Transformer` モジュールは本体を `AutoModel` で読むので、`import staticlm` さえすれば `trust_remote_code` は要りません。

```python
import staticlm  # static_lm を Auto クラスに登録する
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

body = Transformer('outputs/mlm_static/final')  # 学習した StaticLMModel を AutoModel で読む
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(このディレクトリ) で読み直せる
```

本体を読むとき、transformers は masked language model の head(`transform.*`、`lm_head.*`)を想定外の重みとして報告しますが、本体はすべて読み込まれます。mean pooling は padding を除き、双方向の Transformer も padding には attention を向けないので、文の埋め込みは単独でも padding のある batch の中でも同じです。sentence-transformers は staticlm の依存には入っていないので、別に入れてください。このコード例のモジュールと padding を確かめるテストは、sentence-transformers があるときだけ動き(6.3.0 で確認)、ないときは skip されます。対照学習で埋め込みモデルをさらに学習する機能は、まだありません。

### トークンの行を model2vec に書き出す

`to_static_model(tokenizer, normalize=False)` は、`static_lm` のモデル(`StaticLMModel`、`StaticLMForCausalLM`、`StaticLMForMaskedLM`)のトークンの行を、[model2vec](https://github.com/MinishLab/model2vec) の `StaticModel` にします。`StaticModel` は、文をそのトークンの行の平均で埋め込み、Transformer を使いません。`model2vec` extra が必要です(`pip install 'staticlm[model2vec]'`)。

```python
import staticlm  # static_lm を Auto クラスに登録する
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline/final')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline/final')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

書き出すのは入力側だけで、出力層(出力用の別の表 `output_static_table` を含む)は `StaticModel` に入りません。保存先は専用のディレクトリにしてください。model2vec は自分の `config.json` を書くので、モデルの `config.json` が置き換わってしまいます。sentence-transformers は同じディレクトリを `StaticEmbedding` モジュールとして読み、`normalize=True` ならその後に `Normalize` を置きます(sentence-transformers 6.3.0 と model2vec 0.11.0 で確認)。

`StaticModel` の行数は `vocab_size` で、tokenizer のトークン id ごとに 1 行です。トークン `x` の行は、`x` が Transformer の入力に寄与するベクトル、つまり `x` 単独を入れたときの入力の埋め込みの出力です([architecture.md](architecture.md#言語モデル) の表を参照)。幅はどの `input_embedding` でも Transformer の `hidden_size` です。`learned` では学習した行 `W_e[x]` になります。それ以外では学習した射影で、`static` なら `P E[x]`、`static_small` なら `P [E[x]; S[x]]`、`static_init` なら `P E'[x]`(学習済みコピーに `P` をかけたもの)です。そのため `static` でも、元の static な表ではなく学習した結果を書き出します。

位置埋め込み(GPT-2)や、位置と token type の埋め込みと LayerNorm(BERT)は Transformer が入力の埋め込みの後で足すので、行に位置の情報は入りません。ここで書き出すのは行だけです。各トークンを Transformer 全体で埋め込む model2vec の蒸留とは違います。model2vec の `distill` extra(0.11.0)は transformers 5.4 より前を要求し、staticlm では使えません。

## 学習率の scheduler

`lr_scheduler_type` で選びます。同梱の既定は WSD(warmup、stable、decay)です。

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # 1 未満の値は max_steps に対する比
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 10,000 step の 30%。stable は残りの step
  decay_type: linear
  min_lr_ratio: 0.0
```

decay は線形で、学習率は最大値から最後の step の `min_lr_ratio` × 最大値まで直線で下がります。WSD を使う同梱の設定は、どれも `decay_type: linear` を指定しています。cosine で下げたいときは `decay_type: cosine` にします(コマンドラインなら `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`)。transformers にはもう 1 つ `1-sqrt` もあります。`decay_type` を省略すると、transformers は cosine で下げるので、省略しないでください。

以前の版の同梱設定は cosine で下げていました([changelog](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md) を参照)。その設定で学習したモデルと、[distributed.md](distributed.md#実測) と [reproduce.md](reproduce.md#結果) にある WSD の実測値は、cosine の decay を使っています。

stable の区間がない transformers の `cosine` scheduler に替えるには、1 行を変えて WSD 用の引数を外します。

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

コマンドラインなら `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'` です。`linear`、`constant_with_warmup`、`cosine_with_min_lr` など、transformers のほかの scheduler も同じように選べます。

`custom_lr_scheduler: prelim_cosine` は予備実験の scheduler で、step `s` の係数は `min(1, (s+1)/warmup) * 0.5 * (1 + cos(pi * s / max_steps))` です。transformers の `cosine` と違い、cosine が warmup の後ではなく step 0 から始まります。`custom_lr_scheduler` は `lr_scheduler_type` の代わりに使うので、`lr_scheduler_type` と `lr_scheduler_kwargs` は指定しないでください。既定以外の `lr_scheduler_type` か、空でない `lr_scheduler_kwargs` を指定するとエラーになります。`prelim_repro.yaml` から transformers の scheduler に戻すときは、`custom_lr_scheduler` の行を消します。flag では `null` に戻せません。`--custom_lr_scheduler None` は文字列 `None` を渡すことになり、エラーになります。

## optimizer

既定は Trainer の AdamW で、bias と LayerNorm の重みには weight decay をかけません。一方 `config/train/prelim_repro.yaml` は予備実験と同じく、`optim: adamw_torch`、betas (0.9, 0.95)、全パラメータに `weight_decay: 0.01`(`decay_all_parameters: true`)、勾配の clip 1.0 という設定にしてあります。

`use_muon: true` にすると、2 つの optimizer で学習します。[Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)(`torch.optim.Muon`)は、語彙への射影を除くすべての `nn.Linear` と、GPT-2 の Transformer のすべての `Conv1D` の重みを更新します。attention と MLP の行列、入力の射影、`learned` 以外の `output_embedding` の写像 `lm_head.proj` です。残りは `optim` で指定した optimizer が更新します。埋め込みの表、語彙への射影、出力層の語彙と同じ行数の表(`lm_head.small`、`lm_head.rows_table`)、再帰層の重み、bias、LayerNorm の重みです。`muon_learning_rate`(既定 0.02)と `muon_momentum`(既定 0.95)は Muon の設定で、`weight_decay` は Muon の行列と、もう一方の optimizer で decay をかけるパラメータに使います。Muon は行列を 1 step ごとに `1 - muon_learning_rate x weight_decay` 倍するので、同じ `weight_decay` でも、Muon の行列にはもう一方の optimizer の `muon_learning_rate / learning_rate` 倍(0.02 と 1e-3 なら 20 倍)の強さでかかります。torch は Muon の学習率を、保存されている重みの行列ごとに `sqrt(max(1, 行数 / 列数))` 倍します。`muon_learning_rate` と log される値は、この補正をかける前のものです。GPT-2 の `Conv1D` は行列を転置して(入力 x 出力で)持つので、同じ形の研究用のモデルの `nn.Linear` とは倍率が違います。attention の `c_attn` は 1(`qkv` では `sqrt(3)`)、MLP の 1 つ目の行列は 1、2 つ目は 2 です(`nn.Linear` ではそれぞれ 2 と 1)。`optim` は `adamw_torch`、`adamw_torch_fused`、`adafactor`、`sgd` のどれかにしてください。1 つの schedule が両方の学習率を同じ係数で動かし(`reduce_lr_on_plateau` も使えますが、その場合 `muon_learning_rate` は log されません)、checkpoint は両方の状態を保存・復元します。`deepspeed` と一緒に指定するとエラーになり、`use_muon` の設定を変えて checkpoint から再開することもできません。

## GPU を待つ step

CPU は、GPU が今の step を計算している間に次の step の処理を GPU に積みます。ただし step の中で GPU 上の値を読むと、そこで GPU を待ちます。Trainer の次の 2 つの設定は毎 step 値を読むので、staticlm は両方を無効にしています。

- `logging_nan_inf_filter` は毎 step の loss が NaN か inf かを確かめます。staticlm は既定値を `false` にしています(Trainer の既定は `true`)。NaN や無限大の loss が出ると、次の log で学習が止まります([records.md](records.md#nan-や無限大の-loss-で学習が止まる) を参照)。
- `include_num_input_tokens_seen` は batch ごとのトークン数を `.item()` で数えます。Trainer の既定は `no` で、同梱の設定でも指定しなくなりました。staticlm は代わりに step からトークン数を数え、同じ名前で log します([records.md](records.md#トークン数) を参照)。

RTX 3090 で Trainer を使い、交互に 3 回ずつ測った値は、両方有効で 442.5k トークン/秒、両方無効で 450.6k トークン/秒(+1.8%)でした。loss と重みはビット単位で同じです。Trainer の動作に戻すには、設定ファイルかフラグで `logging_nan_inf_filter: true` または `include_num_input_tokens_seen: true` を指定してください。

## batch size とメモリ

最初の 2 つは Trainer の機能で、staticlm はモデルが checkpointing に対応するようにしただけです。3 つ目は staticlm の設定です。

- `gradient_accumulation_steps: k` は、`per_device_train_batch_size` 個の窓の micro-batch を `k` 回流してから optimizer の step を 1 回進めます。モデルの loss は同じ長さの窓の平均で、Trainer は micro-batch ごとの loss を `k` で割るので、`B/4` の micro-batch 4 回の蓄積は、`B` の batch 1 回と同じ勾配になります。同じ窓を SGD で学習してこれを確かめるテストがあります(重みの差は 1e-7 以内)。`max_steps`、`logging_steps`、`save_steps`、scheduler が数えるのは optimizer の step で、micro-batch ではありません。
- `activation_checkpointing: true`(transformers 5 での名前。`gradient_checkpointing` は非推奨の別名)は、Transformer の各層の activation を保持せず、backward で計算し直します。loss と勾配は、使わない場合と同じです(両方をテストで確かめています)。研究用のモデルでは Transformer の層が 1 つ以上必要で、`gru` と `lstm` の backbone や `num_hidden_layers: 0` ではエラーになります。

- `global_batch_size: N`(staticlm の引数。`per_device_train_batch_size` の代わりに使う)は、全プロセス合計の optimizer 1 step あたりの窓の数を固定し、`per_device_train_batch_size = N / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。割り切れない場合と、`per_device_train_batch_size` を既定(8)以外の値にした場合はエラーです。[distributed.md](distributed.md) を参照。

optimizer の 1 step あたりのトークン数 = `per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps x block_size` で、`global_batch_size` を指定したときは `global_batch_size x block_size` です。データ並列のプロセス数は、別々の batch を読むプロセスの数です。world size(普通に `staticlm-train` を動かせば 1、`torchrun` や `accelerate launch` ではプロセス数)を、DeepSpeed AutoTP では `tensor_parallel.autotp_size` で割った数になります(AutoTP の rank どうしは同じ batch を読むため。AutoTP は全プロセスにまたがるので 1 です)。GPU 1 枚で同梱の 32,768 トークンを保ったままメモリを減らすには、`per_device_train_batch_size: 256` と `gradient_accumulation_steps: 4`、または `global_batch_size: 1024` と `gradient_accumulation_steps: 4` を組み合わせます。

## 精度

`bf16: true` のとき、forward は bf16 の autocast の中で計算します。重みと optimizer の状態は float32 のままで、loss は float32 の logits から計算します。`gru` と `lstm` の backbone は autocast を切り、float32 で計算します。同梱の `ds_config` の設定を `deepspeed` で使う場合は、代わりに DeepSpeed 自身の bf16 が働き、モデル全体を bfloat16 にします([distributed.md](distributed.md#deepspeed) を参照)。

## 評価

`staticlm-eval` は `validation_file` の先頭から重ならない窓を `max_eval_samples` 個取って採点します(同梱の設定では `valid.bin` の 32 トークンの窓 4,000 個)。どの指標も窓ごとに計算し、窓の平均と、窓を単位に resample した bootstrap の 95% 区間を報告します。区間は `scipy.stats.bootstrap`(percentile 法、resample の回数は `bootstrap_samples`、`seed` で初期化した NumPy の生成器)で求めます。試作の `boot` と同じ resample を引き、同じ percentile を取ることをテストで確かめています。

| 指標 | 意味 |
|---|---|
| `ce` | トークンの cross-entropy の平均(nats) |
| `ce_q0` 〜 `ce_q3` | 位置を 4 等分したときの、先頭から末尾までの各部分の CE |
| `ce_noise0.2`、`ce_noise0.5` | 文ベクトルの長さの 20% / 50% の長さのランダムな方向を足したときの CE |
| `gen_bag_overlap` | 正しい文ベクトルから greedy に生成したとき、正解のトークンを出せた割合(重複も数える) |
| `gen_bigram_overlap` | 同じことを隣り合う 2 トークンの組で測ったもの |

言語モデルの指標は `ce` で、窓の長さはモデルの `max_position_embeddings` です。`static_lm` では `logits[:, t]` がトークン `t + 1` を予測するので、各窓の最初のトークンは採点しません。二段のモデル(`span_lm`)で計画器を回帰で学習するもの(`plan: joint` か `detach`、および `planner_only`)には、予備実験の計画の指標も付きます。`cos_c` と `cos_o` は予測と正解の内容ベクトル・順序ベクトルの cos(区間の平均)、`first_tok_acc` は予測した順序ベクトルに長さ 1 の行が最も近いトークンが区間の先頭のトークンと一致する割合です。`planner_only` では `ce` はありません。`config/eval/lm.yaml` は予備実験と同じく、`valid.bin` の先頭から 512 トークンの窓を 480 個取り、16 個ずつ採点します。`noise_ratios` と `greedy` は指定しません(どちらもデコーダの項目で、言語モデルではエラーになります)。

`span_lm` で `plan: joint` か `detach` のとき、学習の `loss`(と、`exp(loss)` で求める log の `perplexity`)には重みつきの回帰の loss が入るので、CE ではありません。`ce` は `staticlm-eval` で測ってください。`plan: flow` では CE と重みつきの flow matching の loss の和で、`staticlm-eval` の `ce` は正解の区間ベクトルを与えたときの CE です。

### 生成の質

`evaluator_name_or_path` を指定すると、`staticlm-eval` は予備実験の `flow.py` と同じく、各窓の続きを生成して採点します。先頭の `prefix_length` トークンを prompt とし、モデルが `max_new_tokens` トークンを足し、別に学習した `static_lm`(評価用モデル。試作では 8 層)が新しいトークンを採点します。`config/eval/lm_generation.yaml` は窓 256 個、prompt 256 トークン、新しいトークン 64 個です。

| 指標 | 意味 |
|---|---|
| `<label>/nll` | 評価用モデルでの新しいトークンの平均 CE。低いほどよいとは限らない(繰り返しの多い文は低くなる) |
| `<label>/distinct` | 新しいトークンのうち異なるトークンの割合。`nll` と並べて読む |
| `<label>/match_gold` | 新しいトークンのうち、同じ位置の正解と一致する割合 |
| `flow<N>/cos_to_gold_code` | サンプルした区間ベクトルと、正解の区間の本当のベクトルの cos |
| `flow<N>/recode_cos_c`、`recode_cos_o` | サンプルしたベクトルと、そこから復号した区間のベクトルの cos(内容と順序の部分) |

ラベルは次のとおりです。`gold` は正解の続き(`nll` と `distinct` だけ)、`sample_t<T>` は `static_lm` を `temperatures` の各温度でサンプルしたもの。`plan: flow` の `span_lm` では、`flow<N>` が `flow_steps` の各ステップ数 `N` の Euler 法で区間ベクトルをサンプルし、区間を greedy に復号したもの、`oracle` が正解の区間ベクトルを同じ方法で復号したものです。区間を復号する間、それより前の区間は自分のトークンのベクトルを使います(試作と同じ)。評価用モデルは、`bf16: true` でも試作と同じく float32 で採点します。試作との違いは次のとおりです。試作のラベル `flow` と `flow8` は、ここでは `flow32` と `flow8` です。`distinct` にも窓ごとの区間を付けます(試作は 64 窓のバッチごとに平均していました)。`cos_to_gold_code` は窓ごとに区間で平均してから bootstrap します(試作は (窓, 区間) の組を resample していました。平均は同じで、区間の幅が変わります)。`target: content` では `recode_cos_o` を出しません(試作は正解の順序ベクトルから計算した値を出していました)。`temperatures` と `flow_steps` は、重複のない正の値にしてください。

### 結果の JSON

```json
{
  "model_name_or_path": "outputs/default/final",
  "validation_file": "data/wikitext103_potion8m/valid.bin",
  "num_windows": 4000,
  "window_length": 32,
  "device": "NVIDIA A100-SXM4-40GB",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35},
    "ce_q0": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
  }
}
```

`metrics` の各項目は同じ 3 つの値を持ちます。上の数値は形を示すためのものです。

## Slurm

`scripts/slurm/setup.sbatch` は pip で venv を作り(計算ノードに uv がなくても動く)、`scripts/slurm/train_eval.sbatch` は 1 つの設定で学習して評価します。どちらも作業ディレクトリ `$STATICLM_ROOT` から投入します。`$STATICLM_ROOT` には `code/`(このリポジトリ)、`venv/`、`outputs/`、`logs/` を置きます。具体的なコマンドは [reproduce.md](reproduce.md) にあります。

ネットワークのない計算ノードは、static なモデル(`static_model_name_or_path` の表と tokenizer。指定していれば `output_static_model_name_or_path` も)を Hugging Face Hub のキャッシュから読みます。ジョブと同じ `HF_HOME` で、ネットワークのあるノードから先にダウンロードしておき(たとえば `hf download minishlab/potion-base-8M`。run で `static_model_revision` を固定するなら `--revision` も付ける)、ジョブは `HF_HUB_OFFLINE=1` で動かします。
