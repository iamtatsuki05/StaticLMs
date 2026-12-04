# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "staticlm @ git+https://github.com/iamtatsuki05/staticlm",
# ]
# ///
"""Train a small causal language model on the static table of a model2vec model, save it and generate a little.

The model reads the fixed embedding table of potion-base-8M plus a small learned table (`static_small`) into a
one-layer GPT-2, trains with `StaticLMTrainer` on WikiText-2, and saves into `--output_dir` its weights, the tokenizer
and a model card. The defaults train for 500 steps, a few minutes on a laptop CPU.

    uv run examples/train_causal_lm.py
    uv run examples/train_causal_lm.py --max_steps 50 --output_dir outputs/causal_lm_short
    uv run examples/train_causal_lm.py --train_file my_texts.txt   # one text per line

Then generate with ONNX Runtime: uv run examples/generate_onnx.py outputs/causal_lm
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from staticlm import StaticLMForCausalLM, StaticLMTrainer, StaticLMTrainingArguments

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
    # GPT-2's default dropout is 0.1; staticlm asks for every rate to be stated.
    'resid_pdrop': 0.0,
    'embd_pdrop': 0.0,
    'attn_pdrop': 0.0,
    'summary_first_dropout': 0.0,
    'vocab_size': 1,  # staticlm removes GPT-2's token table
    # GPT-2's token 50,256 is not a token of this tokenizer.
    'bos_token_id': None,
    'eos_token_id': None,
}
model = StaticLMForCausalLM.from_model2vec(args.model_name_or_path, input_embedding='static_small', text_config=gpt2)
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
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()
trainer.save_model()  # the weights, the tokenizer and the model card, into output_dir

# Without add_special_tokens=False the prompt would end in [SEP], which ends a text.
inputs = tokenizer(args.prompt, add_special_tokens=False, return_tensors='pt').to(model.device)
generated = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(generated[0]))
