"""Arguments of `staticlm-eval`: two dataclasses read by `HfArgumentParser`, as `staticlm-train` reads its own."""

from dataclasses import dataclass, field

from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType

from staticlm.data.language_modeling import DataArguments
from staticlm.train.arguments import read_arguments

GENERATION_ARGUMENTS = ('prefix_length', 'max_new_tokens', 'temperatures')
"""Arguments that only `evaluator_name_or_path` puts to use."""


@dataclass
class EvalArguments:
    """Which model to score, and the generation settings. `DataArguments` say on which blocks.

    With `evaluator_name_or_path` set, each block's first `prefix_length` tokens are also a prompt: the model appends
    `max_new_tokens` tokens and the evaluator, a separately trained `static_lm` model, scores them, as in the
    preliminary experiment's `flow.py`. The model samples at each of `temperatures`.
    """

    model_name_or_path: str = field(metadata={'help': 'Directory written by save_pretrained, or a Hub id.'})
    output_file: str = field(metadata={'help': 'Where to write the JSON result.'})
    per_device_eval_batch_size: int = field(default=256, metadata={'help': 'Blocks per forward pass.'})
    bf16: bool = field(default=True, metadata={'help': 'Run under bfloat16 autocast on CUDA. Ignored on CPU.'})
    bootstrap_samples: int = field(default=1000, metadata={'help': 'Resamples for the confidence intervals.'})
    seed: int = field(default=0, metadata={'help': 'Seed for the noise, the sampling and the bootstrap.'})
    evaluator_name_or_path: str | None = field(
        default=None,
        metadata={'help': 'A saved static_lm model that scores generated tokens. Unset, nothing is generated.'},
    )
    prefix_length: int = field(default=256, metadata={'help': 'Prompt tokens per block.'})
    max_new_tokens: int = field(default=64, metadata={'help': 'Tokens to generate.'})
    temperatures: list[float] = field(
        default_factory=lambda: [1.0, 0.7], metadata={'help': 'Sampling temperatures for static_lm.'}
    )

    def __post_init__(self) -> None:
        for name in ('per_device_eval_batch_size', 'bootstrap_samples', 'prefix_length'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive, got {getattr(self, name)}')
        if self.max_new_tokens < 2:
            raise ValueError(f'max_new_tokens must be at least 2, got {self.max_new_tokens}')
        # The values name metrics (sample_t1.0), so an integer from a YAML file is written as a float.
        self.temperatures = [float(temperature) for temperature in self.temperatures]
        if any(temperature <= 0 for temperature in self.temperatures):
            raise ValueError(f'temperatures must be positive, got {self.temperatures}')
        # Each value names its own metrics; a repeat would add the same blocks twice to one metric.
        if len(set(self.temperatures)) != len(self.temperatures):
            raise ValueError(f'temperatures must be distinct, got {self.temperatures}')


def parse_arguments(argv: list[str]) -> tuple[EvalArguments, DataArguments]:
    """Parse `[CONFIG_FILE] [--flag value ...]` into `EvalArguments` and `DataArguments`; see
    `staticlm.train.arguments.read_arguments`.

    Setting a generation argument without `evaluator_name_or_path` is an error, since nothing would be generated.
    """
    parser = HfArgumentParser([DataClassType(EvalArguments), DataClassType(DataArguments)])
    given = read_arguments(parser, argv)
    unused = [name for name in GENERATION_ARGUMENTS if name in given]
    if unused and given.get('evaluator_name_or_path') is None:
        raise ValueError(f'{unused} only apply to generation, which needs evaluator_name_or_path')
    if given.get('dataset_name') is None and given.get('validation_file') is None:
        raise ValueError('set dataset_name or validation_file')
    args, data_args = parser.parse_dict(given)
    return args, data_args
