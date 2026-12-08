# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlms @ git+https://github.com/iamtatsuki05/StaticLMs",
#     "sentence-transformers>=6.3.0",
# ]
# ///
"""Train a small masked language model on a frozen model2vec table and export a sentence-transformers encoder.

This script feeds the frozen embedding table of `potion-base-8M` plus a narrow learned table (`static_small`) into
a one-layer BERT backbone and trains on WikiText-2 masked tokens with `StaticLMTrainer`. It saves the masked LM,
tokenizer, and model card to `--output_dir`, and exports the encoder body with mean pooling to `--encoder_dir` in
sentence-transformers format (`modules.json`, `1_Pooling/`, `config_sentence_transformers.json`), loadable via
`SentenceTransformer(encoder_dir)` after `import staticlms`. The default 500-step run finishes in a few minutes on
a laptop CPU.

    uv run examples/train_masked_lm.py
    uv run examples/train_masked_lm.py --max_steps 20 --encoder_dir outputs/encoder_short

To evaluate the exported encoder on STS-B:
    uv run examples/evaluate_embeddings.py outputs/sentence_encoder
"""

import argparse

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from staticlms import StaticLMForMaskedLM, StaticLMTrainer, StaticLMTrainingArguments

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
    'vocab_size': 1,  # StaticLMs replaces BERT's token embedding table
    # BERT defaults to 0.1 dropout; StaticLMs requires every dropout rate to be set explicitly.
    'hidden_dropout_prob': 0.0,
    'attention_probs_dropout_prob': 0.0,
    # StaticLMs ignores token_type_ids, so a second token-type row would remain untrained.
    'type_vocab_size': 1,
}
model = StaticLMForMaskedLM.from_model2vec(args.model_name_or_path, input_embedding='static_small', text_config=bert)
tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
model.config.text_start_token_id = tokenizer.cls_token_id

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
trainer.save_model()
trainer.create_model_card()

# sentence-transformers' Transformer module loads StaticLMModel via AutoModel (logging the unused MLM head weights
# as UNEXPECTED). Pass max_seq_length explicitly because the potion-base-8M tokenizer sets model_max_length to 1M,
# which exceeds BERT's position embeddings.
body = Transformer(args.output_dir, max_seq_length=args.max_length)
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
encoder.save_pretrained(args.encoder_dir)
print(f'saved the sentence-transformers model to {args.encoder_dir}')
