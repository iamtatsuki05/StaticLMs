import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.backend.test_onnx_recurrent import V, save_rwkv7
from tests.text_data import FIRST_WORD_ID, save_tokenizer

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))
import library_parity


# Eight graph exports (the library's four and the research tool's four) before the first run.
@pytest.mark.timeout(300)
def test_the_library_and_the_research_tool_pick_the_same_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ('onnx', 'onnxruntime', 'onnxscript'):
        pytest.importorskip(module)
    model = tmp_path / 'model'
    save_rwkv7(model)
    save_tokenizer(model, V)
    words = [' '.join(f'w{(7 * i + j) % (V - FIRST_WORD_ID)}' for j in range(30)) for i in range(4)]
    pq.write_table(pa.table({'text': words}), tmp_path / 'dev.parquet')
    # 83 prompt tokens: a call of 64 and one of 16, then single tokens.
    arguments = ['--data', str(tmp_path / 'dev.parquet'), '--prompt', '83', '--tokens', '8', '--reps', '1']
    results = {}
    for precision, quantize in (('float32', []), ('int8-output', ['--quantize', 'output'])):
        out = tmp_path / f'{precision}.json'
        argv = ['library_parity.py', str(model), *arguments, *quantize, '--out', str(out)]
        monkeypatch.setattr(sys, 'argv', argv)
        library_parity.main()
        results[precision] = json.loads(out.read_text())

    assert all(result['same_tokens_onnx_sides'] is True for result in results.values())
    assert [result['precision'] for result in results.values()] == ['float32', 'int8-output']
    assert results['float32']['share_of_tokens_as_torch'] == 1.0
    assert all(set(result['ms_per_token']) == {'library', 'research'} for result in results.values())
