import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from staticlms import StaticLMForCausalLM
from staticlms_research.scaling import FAMILIES, SIZE
from tests.text_data import save_tokenizer


def load_tool() -> ModuleType:
    path = Path(__file__).parents[1] / 'tools' / 'ladder_models.py'
    spec = importlib.util.spec_from_file_location('ladder_models', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('body', ['lfm2', 'llama'])
def test_each_model_trains_the_count_of_its_family_and_size(tmp_path: Path, body: str) -> None:
    tokenizer = tmp_path / 'tokenizer'
    tokenizer.mkdir()
    save_tokenizer(tokenizer, 40)

    load_tool().main([str(tmp_path / 'out'), '--tokenizer', str(tokenizer), '--bodies', body, '--sizes', 'S1'])

    for family in ('static', 'twin'):
        model = StaticLMForCausalLM.from_pretrained(tmp_path / 'out' / f'{family}_{body}_S1')
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable == FAMILIES[family].trainable(SIZE['S1'], body)
        assert model.config.get_text_config().model_type == body
