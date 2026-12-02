# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlm @ git+https://github.com/iamtatsuki05/staticlm",
#     "sentence-transformers>=6.3.0",
# ]
# ///
"""Train a small masked language model on the static table of a model2vec model, and save its body as a
sentence-transformers model.

The model reads the fixed embedding table of potion-base-8M plus a small learned table (`static_small`) into a
one-layer BERT and learns to fill in masked tokens of WikiText-2 with `StaticLMTrainer`. The masked language model,
with its tokenizer and model card, goes to `--output_dir`. Its body with mean pooling goes to `--encoder_dir` in the
sentence-transformers format (`modules.json`, `1_Pooling/`, `config_sentence_transformers.json`), which
`SentenceTransformer(encoder_dir)` loads after `import staticlm`. The defaults train for 500 steps, a few minutes on a
laptop CPU.

    uv run examples/train_masked_lm.py
    uv run examples/train_masked_lm.py --max_steps 20 --encoder_dir outputs/encoder_short

Then score the embeddings on STS-B: uv run examples/evaluate_embeddings.py outputs/sentence_encoder
"""

import argparse

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from staticlm import StaticLMForMaskedLM, StaticLMTrainer, StaticLMTrainingArguments

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--model_name_or_path', default='minishlab/potion-base-8M', help='model2vec model and tokenizer')
parser.add_argument('--dataset_name', default='Salesforce/wikitext')
parser.add_argument('--dataset_config_name', default='wikitext-2-raw-v1')
parser.add_argument('--train_file', help='a text file to train on instead of the dataset, one text per line')
parser.add_argument('--max_length', type=int, default=128, help='longer texts are cut to this many tokens')
parser.add_argument('--max_steps', type=int, default=500)
parser.add_argument('--per_device_train_batch_size', type=int, default=32)
parser.add_argument('--output_dir', default='outputs/masked_lm', help='the masked language model')
parser.add_argument('--encoder_dir', default='outputs/sentence_encoder', help='the sentence-transformers model')
parser.add_argument('--use_cpu', action='store_true', help='train on the CPU even when a GPU is available')
args = parser.parse_args()

bert = {
    'model_type': 'bert',
    'hidden_size': 256,
    'num_hidden_layers': 1,
    'num_attention_heads': 4,
    'intermediate_size': 1024,
    'vocab_size': 1,  # staticlm removes BERT's token table
    # BERT's default dropout is 0.1; staticlm asks for every rate to be stated.
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
    # staticlm does not read token_type_ids, so a second token-type row would never be trained.
    'type_vocab_size': 1,
}
model = StaticLMForMaskedLM.from_model2vec(args.model_name_or_path, input_embedding='static_small', text_config=bert)
tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

if args.train_file:
    train = load_dataset('text', data_files=args.train_file, split='train')
else:
    train = load_dataset(args.dataset_name, args.dataset_config_name, split='train')
train = train.filter(lambda row: row['text'].strip() != '')  # WikiText has empty lines between paragraphs
train = train.map(
    lambda batch: tokenizer(batch['text'], truncation=True, max_length=args.max_length),
    batched=True,
    remove_columns=train.column_names,
)

training_args = StaticLMTrainingArguments(
    output_dir=args.output_dir,
    max_steps=args.max_steps,
    per_device_train_batch_size=args.per_device_train_batch_size,
    learning_rate=1e-3,
    warmup_steps=args.max_steps // 10,
    logging_steps=10,
    use_cpu=args.use_cpu,
)
trainer = StaticLMTrainer(
    model=model,
    args=training_args,
    train_dataset=train,
    processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15),
)
trainer.train()
trainer.save_model()  # the weights, the tokenizer and the model card, into output_dir

# Transformer reads the body (StaticLMModel) of the saved masked language model through transformers' AutoModel,
# and logs the head's weights it leaves out as UNEXPECTED. It cannot tell the body's length limit, so give it: the
# tokenizer of potion-base-8M allows a million tokens, and a text longer than the positions of BERT raises.
body = Transformer(args.output_dir, max_seq_length=args.max_length)
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
encoder.save_pretrained(args.encoder_dir)
print(f'saved the sentence-transformers model to {args.encoder_dir}')
