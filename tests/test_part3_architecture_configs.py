"""Regression tests: partie3 must compare distinct architectures.

compare_architectures() used to pass bidirectional=True for every config,
so "LSTM" and "BiLSTM" were the exact same model (same class, same
kwargs) trained twice, and no unidirectional baseline was ever measured
despite the LSTM/GRU/BiLSTM comparison reported in RESULTS.md.

Stdlib only. The partie3 module imports torch/torchaudio/numpy/
matplotlib/tqdm at top level; when any of them is missing, a minimal stub
is installed so the (pure) ARCHITECTURE_CONFIGS table can be imported.
No model is instantiated, so the stubs need no tensor behaviour.
"""
import importlib
import importlib.util
import pathlib
import sys
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PART3 = (REPO_ROOT / "01_architectures_from_scratch" / "partie3"
         / "part3_rnn_lstm.py")


def _stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _ensure_importable():
    try:
        importlib.import_module("torch")
    except ImportError:
        nn = _stub("torch.nn", Module=type("Module", (), {}))
        optim = _stub("torch.optim")
        data = _stub("torch.utils.data",
                     Dataset=type("Dataset", (), {}), DataLoader=object)
        rnn = _stub("torch.nn.utils.rnn",
                    pad_sequence=None,
                    pack_padded_sequence=None,
                    pad_packed_sequence=None)
        utils = _stub("torch.utils", data=data)
        nn_utils = _stub("torch.nn.utils", rnn=rnn)
        nn.utils = nn_utils
        _stub("torch", nn=nn, optim=optim, utils=utils)
    for name in ("torchaudio", "numpy"):
        try:
            importlib.import_module(name)
        except ImportError:
            _stub(name)
    try:
        importlib.import_module("matplotlib.pyplot")
    except ImportError:
        pyplot = _stub("matplotlib.pyplot")
        _stub("matplotlib", pyplot=pyplot)
    try:
        importlib.import_module("tqdm")
    except ImportError:
        _stub("tqdm", tqdm=lambda iterable, **kwargs: iterable)


def _load_part3():
    _ensure_importable()
    spec = importlib.util.spec_from_file_location("part3_rnn_lstm", PART3)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestArchitectureConfigs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.part3 = _load_part3()
        cls.configs = cls.part3.ARCHITECTURE_CONFIGS
        cls.by_name = {name: (model_class, kwargs)
                       for name, model_class, kwargs in cls.configs}

    def test_expected_architectures_in_order(self):
        self.assertEqual(
            [name for name, _, _ in self.configs],
            ["LSTM", "GRU", "BiLSTM", "CNN+LSTM"],
        )

    def test_no_duplicate_config(self):
        distinct = {(model_class, tuple(sorted(kwargs.items())))
                    for _, model_class, kwargs in self.configs}
        self.assertEqual(len(distinct), len(self.configs))

    def test_plain_names_are_unidirectional(self):
        self.assertFalse(self.by_name["LSTM"][1]["bidirectional"])
        self.assertFalse(self.by_name["GRU"][1]["bidirectional"])

    def test_bilstm_is_the_bidirectional_lstm(self):
        lstm_class, lstm_kwargs = self.by_name["LSTM"]
        bilstm_class, bilstm_kwargs = self.by_name["BiLSTM"]
        self.assertIs(lstm_class, bilstm_class)
        self.assertTrue(bilstm_kwargs["bidirectional"])
        # Directionality is the only difference between the pair.
        self.assertEqual(set(lstm_kwargs), set(bilstm_kwargs))

    def test_cnn_frontend_compared_against_bilstm(self):
        # CNN+LSTM stays bidirectional so BiLSTM vs CNN+LSTM isolates
        # the CNN frontend rather than directionality.
        cnn_class, cnn_kwargs = self.by_name["CNN+LSTM"]
        self.assertIs(cnn_class, self.part3.CNNRNNEncoder)
        self.assertEqual(cnn_kwargs["rnn_type"], "lstm")
        self.assertTrue(cnn_kwargs["bidirectional"])


if __name__ == "__main__":
    unittest.main()
