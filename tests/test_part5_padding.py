"""Regression tests: FlexibleASRModel must not read zero padding.

Before the fix, forward() took no lengths, so a bidirectional encoder
started its backward pass inside the padding and the same utterance
scored differently depending on the longest sequence in its batch
(max log-prob drift ~0.5-0.9 on real frames).
"""
import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("optuna")

_PART5 = (
    pathlib.Path(__file__).resolve().parents[1]
    / "01_architectures_from_scratch" / "partie5"
    / "part5_hyperparameter_tuning.py"
)
_spec = importlib.util.spec_from_file_location("part5", _PART5)
part5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(part5)


@pytest.mark.parametrize("architecture", ["lstm", "gru"])
@pytest.mark.parametrize("bidirectional", [True, False])
def test_padding_invariance(architecture, bidirectional):
    torch.manual_seed(0)
    model = part5.FlexibleASRModel(
        input_size=13, output_size=29, architecture=architecture,
        hidden_size=32, num_layers=2, dropout=0.0,
        bidirectional=bidirectional,
    ).eval()
    utterance = torch.randn(1, 11, 13)
    with torch.no_grad():
        alone = model(utterance, torch.tensor([11]))
        for total in (20, 40):
            padded = torch.zeros(1, total, 13)
            padded[:, :11] = utterance
            out = model(padded, torch.tensor([11]))
            # log_probs are (time, batch, vocab); real frames must match
            assert torch.allclose(out[:11], alone, atol=1e-5), (
                f"{architecture} bidir={bidirectional} padded to {total}: "
                f"max drift {(out[:11] - alone).abs().max():.4f}"
            )


def test_forward_without_lengths_still_works():
    model = part5.FlexibleASRModel(13, 29, hidden_size=16).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 9, 13))
    assert out.shape == (9, 2, 29)
