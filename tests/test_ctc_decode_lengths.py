"""Regression tests: greedy CTC decoding must not decode padded frames.

Batches are zero-padded to the longest sample (see ``collate_fn`` in each
partie), so ``log_probs`` contains frames past the end of shorter samples.
``decode_predictions`` used to argmax-decode those padding frames too,
appending spurious characters to shorter transcripts. It now accepts the
per-sample output ``lengths`` and only decodes real frames.

Runs with the stdlib only: when torch (or torchaudio/tqdm) is not installed,
minimal stand-ins are injected so the pure decoding logic can be exercised
on synthetic argmax ids. With torch installed, real tensors are used.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATHS = {
    "part1": "01_architectures_from_scratch/partie1/part1_mlp_mfcc_ctc.py",
    "part2": "01_architectures_from_scratch/partie2/part2_cnn_spectrogram.py",
    "part3": "01_architectures_from_scratch/partie3/part3_rnn_lstm.py",
    "part4": "01_architectures_from_scratch/partie4/part4_transformer.py",
}

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _FakeTensor:
    """Just enough tensor behaviour for decode_predictions/TextEncoder."""

    def __init__(self, data):
        self._data = data

    def transpose(self, dim0, dim1):
        assert (dim0, dim1) == (0, 1)
        return _FakeTensor([list(row) for row in zip(*self._data)])

    def tolist(self):
        return self._data

    def __iter__(self):
        for row in self._data:
            yield _FakeTensor(row)

    def __getitem__(self, item):
        return _FakeTensor(self._data[item])


class _FakeLogProbs:
    """Carries the argmax ids (time x batch) a real log_probs would yield."""

    def __init__(self, argmax_ids):
        self.argmax_ids = argmax_ids


def _install_stubs():
    if not HAS_TORCH:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")

        class _Module:
            pass

        nn_mod.Module = _Module
        torch_mod.nn = nn_mod
        torch_mod.tensor = lambda data, dtype=None: _FakeTensor(data)
        torch_mod.argmax = lambda x, dim=None: _FakeTensor(x.argmax_ids)
        torch_mod.long = "long"
        optim_mod = types.ModuleType("torch.optim")
        utils_mod = types.ModuleType("torch.utils")
        data_mod = types.ModuleType("torch.utils.data")

        class _Dataset:
            pass

        data_mod.Dataset = _Dataset
        data_mod.DataLoader = object
        nn_utils_mod = types.ModuleType("torch.nn.utils")
        rnn_mod = types.ModuleType("torch.nn.utils.rnn")
        rnn_mod.pad_sequence = lambda *a, **k: None
        rnn_mod.pack_padded_sequence = lambda *a, **k: None
        rnn_mod.pad_packed_sequence = lambda *a, **k: None
        sys.modules.update(
            {
                "torch": torch_mod,
                "torch.nn": nn_mod,
                "torch.optim": optim_mod,
                "torch.utils": utils_mod,
                "torch.utils.data": data_mod,
                "torch.nn.utils": nn_utils_mod,
                "torch.nn.utils.rnn": rnn_mod,
            }
        )
    for name in ("torchaudio", "tqdm"):
        if name not in sys.modules:
            try:
                importlib.import_module(name)
            except ImportError:
                stub = types.ModuleType(name)
                if name == "tqdm":
                    stub.tqdm = lambda iterable=None, **k: iterable
                sys.modules[name] = stub


def _load_module(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_log_probs(argmax_ids, vocab_size=28):
    """argmax_ids: list of rows (time) of per-sample token ids (batch)."""
    if not HAS_TORCH:
        return _FakeLogProbs(argmax_ids)
    time_steps = len(argmax_ids)
    batch = len(argmax_ids[0])
    log_probs = torch.full((time_steps, batch, vocab_size), -10.0)
    for t, row in enumerate(argmax_ids):
        for b, token_id in enumerate(row):
            log_probs[t, b, token_id] = 0.0
    return log_probs


_install_stubs()
MODULES = {name: _load_module(name, path) for name, path in MODULE_PATHS.items()}


class DecodePredictionsLengthsTest(unittest.TestCase):
    def _ids(self, encoder, columns):
        """columns: per-sample list of chars ('_' = blank), equal length.

        Returns argmax ids shaped (time, batch)."""
        char_id = dict(encoder.char_to_idx)
        char_id["_"] = encoder.blank_idx
        return [
            [char_id[col[t]] for col in columns] for t in range(len(columns[0]))
        ]

    def test_padding_frames_are_not_decoded(self):
        for name, module in MODULES.items():
            with self.subTest(module=name):
                encoder = module.TextEncoder()
                # Sample 0 has 3 real frames ("hi" after collapse); the
                # x/y/z frames are batch padding. Sample 1 fills all 6.
                ids = self._ids(encoder, ["hhi xyz".replace(" ", ""), "a_bb_c"])
                log_probs = _make_log_probs(ids)
                decoded = module.decode_predictions(
                    log_probs, encoder, lengths=[3, 6]
                )
                self.assertEqual(decoded, ["hi", "abc"])

    def test_blank_separated_repeat_in_padding_not_added(self):
        for name, module in MODULES.items():
            with self.subTest(module=name):
                encoder = module.TextEncoder()
                # Real frames "l_l_" -> "ll"; padding "l_" must not add
                # a third "l" (CTC collapse would keep it: blank between).
                ids = self._ids(encoder, ["l_l_l_"])
                log_probs = _make_log_probs(ids)
                decoded = module.decode_predictions(
                    log_probs, encoder, lengths=[4]
                )
                self.assertEqual(decoded, ["ll"])

    def test_zero_and_oversized_lengths_are_clamped(self):
        for name, module in MODULES.items():
            with self.subTest(module=name):
                encoder = module.TextEncoder()
                ids = self._ids(encoder, ["ab", "cd"])
                log_probs = _make_log_probs(ids)
                decoded = module.decode_predictions(
                    log_probs, encoder, lengths=[0, 99]
                )
                self.assertEqual(decoded, ["", "cd"])

    def test_without_lengths_all_frames_decoded(self):
        # Backward compatibility: omitting lengths keeps the old behaviour.
        for name, module in MODULES.items():
            with self.subTest(module=name):
                encoder = module.TextEncoder()
                ids = self._ids(encoder, ["hhixyz", "a_bb_c"])
                log_probs = _make_log_probs(ids)
                decoded = module.decode_predictions(log_probs, encoder)
                self.assertEqual(decoded, ["hixyz", "abc"])

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_lengths_accepted_as_tensor(self):
        for name, module in MODULES.items():
            with self.subTest(module=name):
                encoder = module.TextEncoder()
                ids = self._ids(encoder, ["hhixyz", "a_bb_c"])
                log_probs = _make_log_probs(ids)
                decoded = module.decode_predictions(
                    log_probs, encoder, lengths=torch.tensor([3, 6])
                )
                self.assertEqual(decoded, ["hi", "abc"])


if __name__ == "__main__":
    unittest.main()
