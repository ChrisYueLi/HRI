import os
import sys
import numpy as np
import torch

# Ensure project root (docker/Ego_speech_filter) is on sys.path
THIS_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.hparams import HParam
from utils.inference_pipeline import InferencePipeline
from model.simple_map import VoiceFilter


class DummyMaskModel(torch.nn.Module):
    """A minimal model that outputs a zero mask with the same shape as input.

    Input shape: [B, T, F]
    Output shape: [B, T, F]
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def make_sine(sr: int, seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    sig = 0.9 * np.sin(2 * np.pi * freq * t)
    return sig.astype(np.float32)


def test_pipeline_runs_cpu():
    # Load config
    config_path = os.path.join(ROOT_DIR, "config", "default.yaml")
    hp = HParam(config_path)

    # Build dummy model and pipeline on CPU
    model = DummyMaskModel()
    pipeline = InferencePipeline(model=model, hp=hp, device="cpu")

    # Create reference and recorded (recorded has a leading offset and noise)
    sr = int(hp.audio.sample_rate)
    ref = make_sine(sr, seconds=2.5, freq=220.0)
    noise = 0.02 * np.random.randn(ref.shape[0]).astype(np.float32)
    recorded = np.concatenate([np.zeros(sr // 2, dtype=np.float32), ref + noise])

    # Run forward
    est = pipeline(recorded, ref)

    assert isinstance(est, np.ndarray)
    assert est.dtype == np.float32
    assert est.size > 0
    assert np.isfinite(est).all()

    # Normalize check: max abs <= 1.0 (with tolerance)
    if est.size:
        assert float(np.max(np.abs(est))) <= 1.0001


def test_pipeline_with_voicefilter_cuda():
    # Skip if CUDA not available
    if not torch.cuda.is_available():
        print("CUDA not available; skipping VoiceFilter CUDA test")
        return

    # Load config and checkpoint
    config_path = os.path.join(ROOT_DIR, "config", "default.yaml")
    chkpt_path = os.path.join(ROOT_DIR, "chkpt", "chkpt_240000.pt")
    assert os.path.isfile(chkpt_path), f"Checkpoint not found: {chkpt_path}"
    hp = HParam(config_path)

    # Build model and load weights on CUDA
    device = torch.device("cuda:0")
    model = VoiceFilter(hp).to(device)
    sd = torch.load(chkpt_path, map_location=device)
    # support both raw state dict or dict with 'model'
    state = sd.get("model", sd)
    model.load_state_dict(state)
    model.eval()

    pipeline = InferencePipeline(model=model, hp=hp, device=str(device))

    # Create synthetic inputs
    sr = int(hp.audio.sample_rate)
    ref = make_sine(sr, seconds=2.0, freq=220.0)
    noise = 0.02 * np.random.randn(ref.shape[0]).astype(np.float32)
    recorded = np.concatenate([np.zeros(sr // 3, dtype=np.float32), ref + noise])

    # Run forward
    est = pipeline(recorded, ref)

    assert isinstance(est, np.ndarray)
    assert est.dtype == np.float32
    assert est.size > 0
    assert np.isfinite(est).all()
    if est.size:
        assert float(np.max(np.abs(est))) <= 1.0001


if __name__ == "__main__":
    test_pipeline_runs_cpu()
    test_pipeline_with_voicefilter_cuda()
    print("inference_pipeline test passed")
