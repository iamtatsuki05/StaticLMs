# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlms @ git+https://github.com/iamtatsuki05/StaticLMs",
# ]
# ///
"""Train a small causal language model on a frozen model2vec embedding table, save it, and sample a continuation.

This script combines the frozen embedding table of `potion-base-8M` with a narrow learned table (`static_small`)
in front of a one-layer GPT-2 backbone, trains on WikiText-2 with `StaticLMTrainer`, and saves the weights,
tokenizer, and model card to `--output_dir`. The default 500-step run finishes in a few minutes on a laptop CPU.

    uv run examples/train_causal_lm.py
    uv run examples/train_causal_lm.py --max_steps 50 --output_dir outputs/causal_lm_short
    uv run examples/train_causal_lm.py --train_file my_texts.txt   # one text per line

To export and run with ONNX Runtime afterwards:
    uv run examples/generate_onnx.py outputs/causal_lm
"""

import argparse

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from staticlms import StaticLMForCausalLM, StaticLMTrainer, StaticLMTrainingArguments

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--model_name_or_path', default='minishlab/potion-base-8M', help='model2vec model and tokenizer')
parser.add_argument('--dataset_name', default='Salesforce/wikitext')
parser.add_argument('--dataset_config_name', default='wikitext-2-raw-v1')
parser.add_argument('--train_file', help='a text file to train on instead of the dataset, one text per line')
parser.add_argument('--max_length', type=int, default=128, help='longer texts are cut to this many tokens')
parser.add_argument('--max_steps', type=int, default=500)
parser.add_argument('--per_device_train_batch_size', type=int, default=32)
parser.add_argument('--output_dir', default='outputs/causal_lm')
parser.add_argument('--use_cpu', action='store_true', help='train on the CPU even when a GPU is available')
parser.add_argument('--prompt', default='The history of')
args = parser.parse_args()

gpt2 = {
    'model_type': 'gpt2',
    'n_embd': 256,
    'n_layer': 1,
    'n_head': 4,
    'n_positions': 512,
    'activation_function': 'gelu',
    # GPT-2 defaults to 0.1 dropout; StaticLMs requires every dropout rate to be set explicitly.
    'resid_pdrop': 0.0,
    'embd_pdrop': 0.0,
    'attn_pdrop': 0.0,
    'summary_first_dropout': 0.0,
    'vocab_size': 1,  # StaticLMs replaces GPT-2's token embedding table
    # GPT-2's default token ID 50,256 is outside the potion-base-8M vocabulary.
    'bos_token_id': None,
    'eos_token_id': None,
}
model = StaticLMForCausalLM.from_model2vec(args.model_name_or_path, input_embedding='static_small', text_config=gpt2)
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
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()
trainer.save_model()
trainer.create_model_card()

# Prepend [CLS] (matching training) and omit [SEP] at the end of the prompt.
prompt_ids = tokenizer(args.prompt, add_special_tokens=False)['input_ids']
if tokenizer.cls_token_id is not None:
    prompt_ids = [tokenizer.cls_token_id, *prompt_ids]
input_ids = torch.tensor([prompt_ids], device=model.device)
generated = model.generate(input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=20)
print(tokenizer.decode(generated[0], skip_special_tokens=True))
