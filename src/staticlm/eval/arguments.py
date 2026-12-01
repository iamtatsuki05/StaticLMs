"""Arguments of `staticlm-eval`: one dataclass read by `HfArgumentParser`, as `staticlm-train` reads its own."""

from dataclasses import dataclass, field

from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from staticlm.train.arguments import read_arguments

GENERATION_ARGUMENTS = ('prefix_length', 'max_new_tokens', 'temperatures', 'flow_steps')
"""Arguments that only `evaluator_name_or_path` puts to use."""


@dataclass
class EvalArguments:
    """Which model to score on which windows, and the generation settings.

    With `evaluator_name_or_path` set, each window's first `prefix_length` tokens are also a prompt: the model appends
    `max_new_tokens` tokens and the evaluator, a separately trained `static_lm` model, scores them, as in the
    preliminary experiment's `flow.py`. A `static_lm` model samples at each of `temperatures`; a `span_lm` model with
    `plan: flow` samples each span vector with each of `flow_steps`, and also decodes the true span vectors (`oracle`).
    """

    model_name_or_path: str = field(metadata={'help': 'Directory written by save_pretrained, or a Hub id.'})
    validation_file: str = field(
        metadata={
            'help': ".bin file of uint16 token ids. Windows of the model's max_position_embeddings tokens are taken "
            'from its start.'
        }
    )
    output_file: str = field(metadata={'help': 'Where to write the JSON result.'})
    max_eval_samples: int = field(default=4000, metadata={'help': 'Number of windows to score.'})
    per_device_eval_batch_size: int = field(default=256, metadata={'help': 'Windows per forward pass.'})
    bf16: bool = field(default=True, metadata={'help': 'Run under bfloat16 autocast on CUDA. Ignored on CPU.'})
    bootstrap_samples: int = field(default=1000, metadata={'help': 'Resamples for the confidence intervals.'})
    seed: int = field(default=0, metadata={'help': 'Seed for the noise, the sampling and the bootstrap.'})
    noise_ratios: list[float] = field(
        default_factory=list,
        metadata={
            'help': 'For each ratio, also score with noise of that relative length on the sentence vector. '
            'ReScan decoder only.'
        },
    )
    greedy: bool = field(
        default=False,
        metadata={'help': 'Also decode greedily from the true sentence vector and score word overlap. ReScan only.'},
    )
    evaluator_name_or_path: str | None = field(
        default=None,
        metadata={'help': 'A saved static_lm model that scores generated tokens. Unset, nothing is generated.'},
    )
    prefix_length: int = field(default=256, metadata={'help': 'Prompt tokens per window.'})
    max_new_tokens: int = field(
        default=64, metadata={'help': 'Tokens to generate. A multiple of span_length for span_lm.'}
    )
    temperatures: list[float] = field(
        default_factory=lambda: [1.0, 0.7], metadata={'help': 'Sampling temperatures for static_lm.'}
    )
    flow_steps: list[int] = field(
        default_factory=lambda: [32, 8], metadata={'help': 'Euler steps of the flow sampler for span_lm.'}
    )

    def __post_init__(self) -> None:
        for name in ('max_eval_samples', 'per_device_eval_batch_size', 'bootstrap_samples', 'prefix_length'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.max_new_tokens < 2:
            raise ValueError(f'max_new_tokens must be at least 2, got {self.max_new_tokens}')
        # The values name metrics (ce_noise0.2, sample_t1.0), so an integer from a YAML file is written as a float.
        self.noise_ratios = [float(ratio) for ratio in self.noise_ratios]
        self.temperatures = [float(temperature) for temperature in self.temperatures]
        if any(temperature <= 0 for temperature in self.temperatures):
            raise ValueError(f'temperatures must be positive, got {self.temperatures}')
        if any(steps < 1 for steps in self.flow_steps):
            raise ValueError(f'flow_steps must be positive, got {self.flow_steps}')
        for name in ('temperatures', 'flow_steps'):
            values = getattr(self, name)
            # Each value names its own metrics; a repeat would add the same windows twice to one metric.
            if len(set(values)) != len(values):
                raise ValueError(f'{name} must be distinct, got {values}')


def parse_arguments(argv: list[str]) -> EvalArguments:
    """Parse `[CONFIG_FILE] [--flag value ...]` into `EvalArguments`; see `staticlm.train.arguments.read_arguments`.

    Setting a generation argument without `evaluator_name_or_path` is an error, since nothing would be generated.
    """
    parser = HfArgumentParser(DataClassType(EvalArguments))
    given = read_arguments(parser, argv)[1]
    unused = [name for name in GENERATION_ARGUMENTS if name in given]
    if unused and given.get('evaluator_name_or_path') is None:
        raise ValueError(f'{unused} only apply to generation, which needs evaluator_name_or_path')
    (args,) = parser.parse_dict(given)
    return args
