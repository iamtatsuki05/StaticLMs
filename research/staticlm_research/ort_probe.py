"""The step graph of `staticlm.export_onnx_model` run with onnxruntime and numpy alone, as a deployment would run it.

    python -P ort_probe.py GRAPH IDS.npy [--save_logits OUT.npy]

decodes the `(B, T)` ids of `IDS.npy` one position at a time from an empty cache and prints, as JSON, the peak resident
memory of the process so far (MB) after importing numpy and onnxruntime, after opening the session and
after the last step, and the bytes of the cache. `staticlm_research.analyses memory` runs it in a child process, so that what it measures
holds no torch, transformers or staticlm, which a process serving the graph does not import. Run with `-P`: the
script's directory holds modules whose names could shadow others.

The cache is allocated once for all `T` positions (`OnnxBackend` grows it by 64 positions, copying it); a position
not yet written is masked as `OnnxBackend` masks it. One intra-op thread.
"""

import argparse
import json
import resource
from pathlib import Path
from typing import Any

import numpy as np


def peak_mb() -> float:
    """The peak resident memory of this process so far, MB.

    On Linux, `VmHWM` of `/proc/self/status`: `ru_maxrss` survives `execve`, so in a child process it reports the
    parent's peak when that is higher. On macOS, `ru_maxrss` (bytes there).
    """
    status = Path('/proc/self/status')
    if status.is_file():
        line = next(line for line in status.read_text().splitlines() if line.startswith('VmHWM:'))
        return int(line.split()[1]) * 1024 / 1e6
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def empty_states(session: Any, batch: int, capacity: int) -> dict[str, np.ndarray]:
    """Zero cache inputs of a graph for `batch` rows: key and value buffers of `capacity` positions, and the last
    inputs of each LFM2 short convolution."""
    states = {}
    for i in session.get_inputs()[4:]:
        shape = (
            (batch, i.shape[1], i.shape[2]) if i.name.endswith('.conv') else (batch, i.shape[1], capacity, i.shape[3])
        )
        states[i.name] = np.zeros(shape, dtype=np.float32)
    return states


def prompt_feed(session: Any, ids: np.ndarray) -> dict[str, np.ndarray]:
    """The inputs that score a whole prompt `(B, T)` in one call from an empty cache."""
    batch, length = ids.shape
    return {
        'input_ids': ids,
        'position_ids': np.broadcast_to(np.arange(length, dtype=np.int64), ids.shape).copy(),
        'past_bias': np.zeros((batch, 0), dtype=np.float32),
        'new_bias': np.broadcast_to(
            np.where(np.tri(length, dtype=bool), 0, -np.inf).astype(np.float32), (batch, length, length)
        ).copy(),
        **empty_states(session, batch, 0),
    }


def decode_states(session: Any, ids: np.ndarray) -> tuple[np.ndarray, int]:
    """`decode` for a step graph whose inputs are `input_ids` and states that it returns whole (`state.<i>`, the
    research package's recurrent step graphs)."""
    names = [i.name for i in session.get_inputs()[1:]]
    states = [np.zeros((ids.shape[0], *i.shape[1:]), dtype=np.float32) for i in session.get_inputs()[1:]]
    scores = np.empty(0, dtype=np.float32)
    for t in range(ids.shape[1]):
        scores, *states = session.run(None, {'input_ids': ids[:, t : t + 1]} | dict(zip(names, states, strict=True)))
    return scores, sum(state.nbytes for state in states)


def decode(session: Any, ids: np.ndarray) -> tuple[np.ndarray, int]:
    """Feed `ids` one position at a time; return the scores after the last and the bytes of the cache (of the states
    of a recurrent step graph, `decode_states`)."""
    if [i.name for i in session.get_inputs()[1:2]] == ['state.0']:
        return decode_states(session, ids)
    batch, length = ids.shape
    states = empty_states(session, batch, length)
    bias = np.full((batch, length), -np.inf, dtype=np.float32)
    new_bias = np.zeros((batch, 1, 1), dtype=np.float32)
    names = list(states)
    scores = np.empty(0, dtype=np.float32)
    for t in range(length):
        feed = {
            'input_ids': ids[:, t : t + 1],
            'position_ids': np.full((batch, 1), t, dtype=np.int64),
            'past_bias': bias,
            'new_bias': new_bias,
        }
        scores, *new = session.run(None, feed | states)
        for name, rows in zip(names, new, strict=True):
            if name.endswith('.conv'):
                states[name] = rows
            else:
                states[name][:, :, t : t + 1] = rows
        bias[:, t] = 0
    return scores, sum(state.nbytes for state in states.values())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('graph')
    parser.add_argument('ids', help='A .npy file of (B, T) int64 token ids.')
    parser.add_argument('--save_logits', help='Write the scores after the last position to this .npy file.')
    args = parser.parse_args(argv)
    import onnxruntime as ort

    ids = np.load(args.ids)
    imports = peak_mb()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(args.graph, options, providers=['CPUExecutionProvider'])
    loaded = peak_mb()
    scores, cache = decode(session, ids)
    if args.save_logits:
        np.save(args.save_logits, scores)
    peaks = {'peak_imports_mb': imports, 'peak_loaded_mb': loaded, 'peak_decoded_mb': peak_mb()}
    print(json.dumps(peaks | {'cache_mb': cache / 1e6}))


if __name__ == '__main__':
    main()
