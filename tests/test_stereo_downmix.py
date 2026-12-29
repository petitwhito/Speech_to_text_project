"""Regression tests: SpeechDataset must downmix multi-channel audio to mono.

soundfile returns (frames,) for mono but (frames, channels) for stereo.
The five from-scratch scripts fed that array straight into
``torch.tensor(...).unsqueeze(0)``, so a stereo file reached the resampler
and the feature extractor as (1, frames, channels) -- with the channel axis
where those transforms expect time -- instead of the single channel-first
waveform (1, frames) the extractors are written for (``squeeze(0)``).

The dataset boundary is tested with a fake ``soundfile`` module (no audio
files needed) and a capturing fake feature extractor.  When torch /
torchaudio / matplotlib / tqdm / optuna are not installed, minimal stubs
stand in for them so the scripts can be imported; with the real packages
installed the same tests run against them (the resampling case then uses
the real torchaudio Resample).  No model, MFCC or training code is run.
"""

import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "01_architectures_from_scratch/partie1/part1_mlp_mfcc_ctc.py",
    "01_architectures_from_scratch/partie2/part2_cnn_spectrogram.py",
    "01_architectures_from_scratch/partie3/part3_rnn_lstm.py",
    "01_architectures_from_scratch/partie4/part4_transformer.py",
    "01_architectures_from_scratch/partie5/part5_hyperparameter_tuning.py",
]

# Fake audio served by the fake soundfile module, keyed by the path the
# dataset is asked to load: (samples as soundfile would return them, sr).
FAKE_AUDIO = {
    "stereo.wav": (np.array([[1.0, 3.0], [2.0, 4.0], [-1.0, 1.0], [0.0, 2.0]]), 16000),
    "mono.wav": (np.array([0.5, -0.5, 0.25]), 16000),
    "three_channel.wav": (np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]), 16000),
    "one_channel_2d.wav": (np.array([[2.0], [4.0]]), 16000),
    "stereo_8k.wav": (np.array([[1.0, 3.0], [2.0, 4.0], [-1.0, 1.0], [0.0, 2.0]]), 8000),
}


class _FakeTensor:
    """Minimal stand-in for torch.Tensor (numpy-backed), used only when
    torch is not installed."""

    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    @property
    def shape(self):
        return self.array.shape

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.array, dim))


def _install_stubs():
    """Stub only the packages that are actually missing."""
    try:
        importlib.import_module("torch")
    except ImportError:
        torch = types.ModuleType("torch")
        torch.float32 = "float32"
        torch.long = "long"
        torch.tensor = lambda data, dtype=None: _FakeTensor(data)

        nn = types.ModuleType("torch.nn")
        nn.Module = type("Module", (), {})
        torch.nn = nn

        optim = types.ModuleType("torch.optim")
        torch.optim = optim

        utils = types.ModuleType("torch.utils")
        data = types.ModuleType("torch.utils.data")
        data.Dataset = type("Dataset", (), {})
        data.DataLoader = type("DataLoader", (), {})
        utils.data = data
        torch.utils = utils

        nn_utils = types.ModuleType("torch.nn.utils")
        rnn = types.ModuleType("torch.nn.utils.rnn")
        rnn.pad_sequence = lambda *a, **k: None
        rnn.pack_padded_sequence = lambda *a, **k: None
        rnn.pad_packed_sequence = lambda *a, **k: None
        nn_utils.rnn = rnn
        nn.utils = nn_utils

        sys.modules.update(
            {
                "torch": torch,
                "torch.nn": nn,
                "torch.optim": optim,
                "torch.utils": utils,
                "torch.utils.data": data,
                "torch.nn.utils": nn_utils,
                "torch.nn.utils.rnn": rnn,
            }
        )

    try:
        importlib.import_module("torchaudio")
    except ImportError:
        torchaudio = types.ModuleType("torchaudio")
        transforms = types.ModuleType("torchaudio.transforms")

        class _Resample:
            """Identity resampler: shape in == shape out, so the test can
            check what shape the dataset hands to the resampler."""

            def __init__(self, orig_freq, new_freq):
                self.orig_freq = orig_freq
                self.new_freq = new_freq

            def __call__(self, waveform):
                return waveform

        transforms.Resample = _Resample
        torchaudio.transforms = transforms
        sys.modules["torchaudio"] = torchaudio
        sys.modules["torchaudio.transforms"] = transforms

    for name in ("matplotlib", "matplotlib.pyplot", "tqdm", "optuna",
                 "optuna.visualization"):
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
    if not hasattr(sys.modules["tqdm"], "tqdm"):
        sys.modules["tqdm"].tqdm = lambda iterable=None, **k: iterable
    for func in ("plot_optimization_history", "plot_param_importances"):
        if not hasattr(sys.modules["optuna.visualization"], func):
            setattr(sys.modules["optuna.visualization"], func, lambda *a, **k: None)


def _install_fake_soundfile():
    fake = types.ModuleType("soundfile")

    def read(path):
        samples, sample_rate = FAKE_AUDIO[path]
        return samples.copy(), sample_rate

    fake.read = read
    sys.modules["soundfile"] = fake


class _CapturingExtractor:
    sample_rate = 16000

    def __init__(self):
        self.waveform = None

    def extract(self, waveform):
        self.waveform = waveform
        return waveform


class _FakeTextEncoder:
    def encode(self, text):
        return text


def _to_numpy(waveform):
    if hasattr(waveform, "detach"):  # real torch.Tensor
        return waveform.detach().cpu().numpy()
    return waveform.array  # _FakeTensor stub


def _load_script(relative_path):
    name = "speech_script_" + Path(relative_path).stem
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StereoDownmixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_stubs()
        _install_fake_soundfile()
        cls.modules = {path: _load_script(path) for path in SCRIPTS}

    def _waveform_seen_by_extractor(self, module, audio_path):
        extractor = _CapturingExtractor()
        dataset = module.SpeechDataset(
            [audio_path], ["hello"], extractor, _FakeTextEncoder()
        )
        dataset[0]
        return _to_numpy(extractor.waveform)

    def test_stereo_is_downmixed_to_mono(self):
        for path, module in self.modules.items():
            with self.subTest(script=path):
                waveform = self._waveform_seen_by_extractor(module, "stereo.wav")
                self.assertEqual(waveform.shape, (1, 4))
                np.testing.assert_allclose(waveform, [[2.0, 3.0, 0.0, 1.0]])

    def test_mono_is_unchanged(self):
        for path, module in self.modules.items():
            with self.subTest(script=path):
                waveform = self._waveform_seen_by_extractor(module, "mono.wav")
                self.assertEqual(waveform.shape, (1, 3))
                np.testing.assert_allclose(waveform, [[0.5, -0.5, 0.25]])

    def test_more_than_two_channels_are_averaged(self):
        for path, module in self.modules.items():
            with self.subTest(script=path):
                waveform = self._waveform_seen_by_extractor(
                    module, "three_channel.wav"
                )
                self.assertEqual(waveform.shape, (1, 2))
                np.testing.assert_allclose(waveform, [[1.0, 1.0]])

    def test_single_channel_2d_is_flattened(self):
        for path, module in self.modules.items():
            with self.subTest(script=path):
                waveform = self._waveform_seen_by_extractor(
                    module, "one_channel_2d.wav"
                )
                self.assertEqual(waveform.shape, (1, 2))
                np.testing.assert_allclose(waveform, [[2.0, 4.0]])

    def test_stereo_at_other_sample_rate_stays_single_channel(self):
        # The resampler must receive (1, frames): before the fix it got
        # (1, frames, 2) and treated the 2 channels as the time axis.
        # With the stub resampler the length is unchanged; with real
        # torchaudio 8 kHz -> 16 kHz roughly doubles it.  Either way the
        # extractor must see exactly one channel.
        for path, module in self.modules.items():
            with self.subTest(script=path):
                waveform = self._waveform_seen_by_extractor(module, "stereo_8k.wav")
                self.assertEqual(waveform.ndim, 2)
                self.assertEqual(waveform.shape[0], 1)
                self.assertGreaterEqual(waveform.shape[1], 4)


if __name__ == "__main__":
    unittest.main()
