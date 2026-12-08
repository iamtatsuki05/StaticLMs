---
{{ card_data }}
---

{{ marker }}

# {{ model_name }}

A [StaticLMs](https://github.com/iamtatsuki05/StaticLMs) model (`{{ architecture }}`) built on the vocabulary and static embedding table of a [model2vec](https://github.com/MinishLab/model2vec) model for fast CPU inference.

## Installation

```bash
{{ install }}
```

## Usage

Import `staticlms` before calling `transformers` so the `Auto*` classes recognize the architecture, and pass the task name to `pipeline(...)` (Hub metadata sets `library_name: staticlms`, so `pipeline(model=...)` cannot infer the task). The model directory must also contain the tokenizer files; `staticlms train` saves them alongside the weights, or call `tokenizer.save_pretrained(directory)` after `model.save_pretrained(directory)`.{% if model_id == placeholder %} Replace `{{ placeholder }}` with a Hub repository ID or local directory.{% endif %}

```python
import staticlms
from transformers import pipeline

{% if pipeline_tag == 'text-generation' -%}
generator = pipeline('text-generation', model='{{ model_id }}')
# Pass add_special_tokens=False so the tokenizer does not append [SEP] to the prompt.
print(generator('The history of', max_new_tokens=32, add_special_tokens=False{% if not uses_dynamic_cache %}, use_cache=False{% endif %}))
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
For faster CPU generation, install the `onnx` extra (`{{ install_onnx }}`) and run the model on ONNX Runtime with `StaticLMGenerator`. When the model files include no saved ONNX graph, the first load exports one in memory; call `staticlms.export_onnx_model(directory)` to save it under `onnx/`. `staticlms.export_dynamic_quantized_onnx_model(directory)` writes an int8-quantized graph for higher throughput at some accuracy cost (check its cross-entropy on your data before deployment). See the [CPU generation guide](https://github.com/iamtatsuki05/StaticLMs/blob/main/docs/en/guides/generation.md).

```python
from transformers import AutoTokenizer

from staticlms import StaticLMGenerator

tokenizer = AutoTokenizer.from_pretrained('{{ model_id }}')
generator = StaticLMGenerator.from_pretrained('{{ model_id }}', backend='onnx')
{% if start_token_id is not none -%}
ids = [[{{ start_token_id }}, *tokenizer('The history of', add_special_tokens=False)['input_ids']]]
{% else -%}
ids = tokenizer(['The history of'], add_special_tokens=False, return_tensors='np')['input_ids']
{% endif -%}
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=32)))
```
{% endif %}
{%- if pipeline_tag == 'fill-mask' %}
Use the trained encoder body with [sentence-transformers](https://sbert.net):

```python
import staticlms
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# Pass the model's sequence length limit; sentence-transformers otherwise reads it from the tokenizer.
body = Transformer('{{ model_id }}', max_seq_length={{config.get_text_config().max_position_embeddings}})
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['The cat sat on the mat.'])
```
{% endif %}
## Model

- Static table: {{ table_source or 'not recorded' }}{% if config.static_table_random_seed is not none %}, replaced with standard normal noise from seed {{ config.static_table_random_seed }}{% endif %}. {{ '{:,}'.format(config.vocab_size) }} rows of width {{ config.embedding_size }}{% if config.static_table_rows is not none %} (the first of its {{ '{:,}'.format(config.static_table_rows) }} rows, matching the tokenizer vocabulary){% endif %}{% if table_values != '0' %}, frozen during training{% else %}; omitted from the weight files because the layers learn their own weights{% if 'static_init' in [config.input_embedding, config.output_embedding] %} initialized from this table{% endif %}{% endif %}.
{%- if output_table_source %}
- Separate output table: {{ output_table_source }}, width {{ config.output_embedding_size }}.
{%- endif %}
- Input embedding: `{{ config.input_embedding }}`{% if pipeline_tag in ['text-generation', 'fill-mask'] %}; output layer: `{{ config.output_embedding }}`{% if config.output_static_unit %} (unit-norm static rows){% endif %}{% endif %}.
- Transformer: {{ transformer }}.
- Trained parameters: {{ trained_parameters }}. Values in the weight files: {{ saved_values }}, the parameter count shown on the Hub, including frozen static tables ({{ table_values }} values).
{% if hyperparameters %}
## Training

{% for name, value in hyperparameters.items() -%}
- {{ name }}: {{ value }}
{% endfor -%}
{% endif -%}
{% if results %}
## Results

{% if best_step is not none -%}
The saved weights are those of step {{ best_step }}, selected by `load_best_model_at_end`.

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
@misc{staticlms2026,
  title  = {{ '{{' }}StaticLMs{{ '}}' }},
  author = {{ '{{' }}The StaticLMs authors{{ '}}' }},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/StaticLMs}
}
```
