"""Regression tests for the fine-tuning train/eval split.

Both fine-tuning scripts used to run their final "test inference" on
``validation[:1]`` -- sample 0, which belongs to the training split
(the first MAX_TRAIN_SAMPLES samples) -- so the printed transcription
showed memorization, not generalization. The split also silently
produced an empty eval set when MAX_TRAIN_SAMPLES was edited past the
number of available samples, although training evaluates with
``load_best_model_at_end=True``.

Stdlib only: torch/transformers/datasets/evaluate are stubbed before
importing the scripts, since only the pure split helper is exercised.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FINETUNING_DIR = REPO_ROOT / "02_finetuning_pretrained"
SCRIPT_NAMES = ["finetune_wav2vec2.py", "finetune_whisper.py"]


def _stub_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules.setdefault(name, module)
    return sys.modules[name]


def _install_stubs():
    _stub_module("torch", Tensor=object)
    _stub_module("datasets", load_dataset=None, Audio=object, Dataset=object)
    _stub_module(
        "transformers",
        Wav2Vec2Processor=object,
        Wav2Vec2ForCTC=object,
        TrainingArguments=object,
        Trainer=object,
        WhisperProcessor=object,
        WhisperForConditionalGeneration=object,
        Seq2SeqTrainingArguments=object,
        Seq2SeqTrainer=object,
    )
    _stub_module("evaluate")
    _stub_module("numpy")


def _load_script(filename):
    _install_stubs()
    spec = importlib.util.spec_from_file_location(
        filename.removesuffix(".py"), FINETUNING_DIR / filename
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SplitTrainEvalSamplesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = {name: _load_script(name) for name in SCRIPT_NAMES}

    def test_default_split_is_disjoint_and_held_out(self):
        # 73 dummy samples, defaults 60 train / 13 eval.
        for name, module in self.modules.items():
            with self.subTest(script=name):
                train, eval_ = module.split_train_eval_samples(list(range(73)))
                self.assertEqual(train, list(range(60)))
                self.assertEqual(eval_, list(range(60, 73)))
                self.assertTrue(set(train).isdisjoint(eval_))
                # The qualitative inference sample must not be trained on.
                self.assertNotIn(eval_[0], train)

    def test_partial_eval_split_is_allowed(self):
        for name, module in self.modules.items():
            with self.subTest(script=name):
                train, eval_ = module.split_train_eval_samples(list(range(65)))
                self.assertEqual(len(train), 60)
                self.assertEqual(eval_, list(range(60, 65)))

    def test_empty_eval_split_raises(self):
        # Exactly MAX_TRAIN_SAMPLES samples (or fewer) leaves no eval set:
        # this must fail loudly instead of reaching Trainer.
        for name, module in self.modules.items():
            for count in (0, 10, 60):
                with self.subTest(script=name, count=count):
                    with self.assertRaises(ValueError):
                        module.split_train_eval_samples(list(range(count)))

    def test_custom_sizes(self):
        for name, module in self.modules.items():
            with self.subTest(script=name):
                train, eval_ = module.split_train_eval_samples(
                    list(range(10)), max_train_samples=3, max_eval_samples=2
                )
                self.assertEqual(train, [0, 1, 2])
                self.assertEqual(eval_, [3, 4])

    def test_non_positive_sizes_raise(self):
        for name, module in self.modules.items():
            for kwargs in ({"max_train_samples": 0}, {"max_eval_samples": 0},
                           {"max_train_samples": -1}, {"max_eval_samples": -1}):
                with self.subTest(script=name, **kwargs):
                    with self.assertRaises(ValueError):
                        module.split_train_eval_samples(list(range(73)), **kwargs)

    def test_test_inference_uses_held_out_sample(self):
        # main() cannot run here (needs HF models/dataset), so guard the
        # regression statically: no reload of validation[:1] (a training
        # sample), inference reads the first eval sample instead.
        for name in SCRIPT_NAMES:
            with self.subTest(script=name):
                source = (FINETUNING_DIR / name).read_text()
                self.assertNotIn("validation[:1]", source)
                self.assertIn("test_sample = eval_samples[0]", source)


if __name__ == "__main__":
    unittest.main()
