---
{{ card_data }}
---

# {{ model_name }}

A [staticlm](https://github.com/iamtatsuki05/staticlm) model (`{{ architecture }}`): a small Transformer built on the vocabulary and the static embedding table of a [model2vec](https://github.com/MinishLab/model2vec) model, for fast inference on CPU.

## Installation

```bash
{{ install }}
```

## Usage

`import staticlm` registers the model with transformers' Auto classes; without it, transformers does not recognize the architecture. Name the task when you build a pipeline: the Hub lists this model under the staticlm library, so `pipeline(model=...)` without a task stops.

```python
import staticlm
from transformers import pipeline

{% if pipeline_tag == 'text-generation' -%}
generator = pipeline('text-generation', model='{{ model_name }}')
print(generator('The history of', max_new_tokens=32))
{%- elif pipeline_tag == 'fill-mask' -%}
fill = pipeline('fill-mask', model='{{ model_name }}')
print(fill('The capital of France is [MASK].'))
{%- else -%}
extractor = pipeline('feature-extraction', model='{{ model_name }}')
print(extractor('The cat sat on the mat.'))
{%- endif %}
```
{% if pipeline_tag == 'fill-mask' %}
The body is a sentence encoder for [sentence-transformers](https://sbert.net):

```python
import staticlm
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

body = Transformer('{{ model_name }}')
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['The cat sat on the mat.'])
```
{% endif %}
## Model

- Static table: {{ table_source or 'not recorded' }}{% if config.static_table_random_seed is not none %}, replaced by standard normal noise from seed {{ config.static_table_random_seed }} (the random-table control){% endif %}. {{ '{:,}'.format(config.vocab_size) }} rows of width {{ config.embedding_size }}{% if table_values != '0' %}, held fixed: training does not change them{% else %}; the model holds none of them: its layers learn their own rows{% if 'static_init' in [config.input_embedding, config.output_embedding] %}, which start from the table{% endif %}{% endif %}.
{%- if output_table_source %}
- Separate output table: {{ output_table_source }}, width {{ config.output_embedding_size }}.
{%- endif %}
- Input embedding: `{{ config.input_embedding }}`; output layer: `{{ config.output_embedding }}`{% if config.output_static_unit %} with rows of length 1{% endif %}.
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

{% for name, value in results.items() -%}
- {{ name }}: {{ value }}
{% endfor -%}
{% endif %}
## Framework versions

{% for name, value in versions.items() -%}
- {{ name }} {{ value }}
{% endfor %}
## Citation

```bibtex
@misc{staticlm2026,
  title  = {staticlm: Decoding a Sentence from the Sum of Its Static Token Embeddings},
  author = {{ '{{' }}The staticlm authors{{ '}}' }},
  year   = {2026},
  note   = {Software. The accompanying paper is not published yet.},
  url    = {https://github.com/iamtatsuki05/staticlm}
}
```
