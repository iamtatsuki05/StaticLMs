---
{{ card_data }}
---

{{ marker }}

# {{ model_name }}

A [StaticLM](https://github.com/iamtatsuki05/staticlm) model (`{{ architecture }}`): a small Transformer built on the vocabulary and the static embedding table of a [model2vec](https://github.com/MinishLab/model2vec) model, for fast inference on CPU.

## Installation

```bash
{{ install }}
```

## Usage

`import staticlm` registers the model with transformers' Auto classes; without it, transformers does not recognize the architecture. Name the task when you build a pipeline: the Hub lists this model under the `staticlm` library, so `pipeline(model=...)` without a task stops. The model's directory must also hold its tokenizer: `staticlm train` saves it there, and after `model.save_pretrained(directory)` save it with `tokenizer.save_pretrained(directory)`.{% if model_id == placeholder %} Replace `{{ placeholder }}` with the model's Hub id or its directory.{% endif %}

```python
import staticlm
from transformers import pipeline

{% if pipeline_tag == 'text-generation' -%}
generator = pipeline('text-generation', model='{{ model_id }}')
# Without add_special_tokens=False the prompt would end in [SEP], which ends a text.
print(generator('The history of', max_new_tokens=32, add_special_tokens=False))
{%- elif pipeline_tag == 'fill-mask' -%}
fill = pipeline('fill-mask', model='{{ model_id }}')
print(fill('The capital of France is [MASK].'))
{%- elif pipeline_tag == 'text-classification' -%}
classifier = pipeline('text-classification', model='{{ model_id }}')
print(classifier('The cat sat on the mat.'))
{%- else -%}
extractor = pipeline('feature-extraction', model='{{ model_id }}')
print(extractor('The cat sat on the mat.'))
{%- endif %}
```
{% if pipeline_tag == 'text-generation' and onnx_exports %}
To generate faster on a CPU, run the model in ONNX Runtime with `StaticLMGenerator`, which needs the `onnx` extra (`{{ install_onnx }}`). When the model's files hold no ONNX export, the first load exports it in memory; `staticlm.export_onnx_model(directory)` saves it beside the weights. `staticlm.export_dynamic_quantized_onnx_model(directory)` writes a copy with int8 weights, which generates faster but gives other tokens; check its loss before you use it. See [fast generation on a CPU](https://github.com/iamtatsuki05/staticlm/blob/main/docs/en/guides/generation.md).

```python
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator

tokenizer = AutoTokenizer.from_pretrained('{{ model_id }}')
generator = StaticLMGenerator.from_pretrained('{{ model_id }}', backend='onnx')
ids = tokenizer(['The history of'], add_special_tokens=False, return_tensors='np')['input_ids']
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=32)))
```
{% endif %}
{%- if pipeline_tag == 'fill-mask' %}
The body is a sentence encoder for [sentence-transformers](https://sbert.net):

```python
import staticlm
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# sentence-transformers takes the length limit from the tokenizer, not from the model: give it the model's.
body = Transformer('{{ model_id }}', max_seq_length={{config.get_text_config().max_position_embeddings}})
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['The cat sat on the mat.'])
```
{% endif %}
## Model

- Static table: {{ table_source or 'not recorded' }}{% if config.static_table_random_seed is not none %}, replaced by standard normal noise from seed {{ config.static_table_random_seed }} (the random-table control){% endif %}. {{ '{:,}'.format(config.vocab_size) }} rows of width {{ config.embedding_size }}{% if config.static_table_rows is not none %} (the first of its {{ '{:,}'.format(config.static_table_rows) }}: the tokenizer is the first part of the table's own){% endif %}{% if table_values != '0' %}, held fixed: training does not change them{% else %}; the model holds none of them: its layers learn their own rows{% if 'static_init' in [config.input_embedding, config.output_embedding] %}, which start from the table{% endif %}{% endif %}.
{%- if output_table_source %}
- Separate output table: {{ output_table_source }}, width {{ config.output_embedding_size }}.
{%- endif %}
- Input embedding: `{{ config.input_embedding }}`{% if pipeline_tag in ['text-generation', 'fill-mask'] %}; output layer: `{{ config.output_embedding }}`{% if config.output_static_unit %} with rows of length 1{% endif %}{% endif %}.
- Transformer: {{ transformer }}.
- Trained parameters: {{ trained_parameters }}. Values in the weight files: {{ saved_values }}, the size the Hub shows, which includes the fixed static tables ({{ table_values }} values).
{% if hyperparameters %}
## Training

{% for name, value in hyperparameters.items() -%}
- {{ name }}: {{ value }}
{% endfor -%}
{% endif -%}
{% if results %}
## Results

{% if best_step is not none -%}
The saved weights are those of step {{ best_step }}, the best evaluation (`load_best_model_at_end`).

{% endif -%}
{% for name, (value, step) in results.items() -%}
- {{ name }}: {{ value }} (step {{ step }})
{% endfor -%}
{% endif %}
## Framework versions

{% for name, value in versions.items() -%}
- {{ name }} {{ value }}
{% endfor %}
## Citation

```bibtex
@misc{staticlm2026,
  title  = {{ '{{' }}StaticLM{{ '}}' }},
  author = {{ '{{' }}The StaticLM authors{{ '}}' }},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/staticlm}
}
```
