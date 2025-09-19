import numpy as np
import torch
import librosa
from scipy.signal import correlate
from typing import Tuple
from utils.audio import Audio
from model.simple_map import VoiceFilter
import soundfile as sf
from os.path import join
import argparse



class InferencePipeline(torch.nn.Module):
    """Inference pipeline for voice filtering/separation.

    Inputs:
    - `recorded`: The recorded/noisy microphone signal (mixture).
    - `reference`: The reference/guide signal of the target speaker
      (e.g., a TTS rendition of the same utterance or an enrollment snippet).

    The pipeline aligns `recorded` to `reference`, computes a spectrogram mask
    from the reference using the provided model, then estimates the target
    signal from the recorded audio via overlap-add over fixed-length frames.

    Inputs are expected as 1-D float32 numpy arrays in the range [-1, 1]
    at `hp.audio.sample_rate`.
    """

    def __init__(self, model: VoiceFilter, hp, device: str = "cuda:0") -> None:
        super(InferencePipeline, self).__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.hp = hp
        self.audio = Audio(self.hp)
        self.model = model

        # Stream parameters (2s frames with 50% overlap)
        self.stream_frame_len = int(self.hp.audio.sample_rate)          # 16000
        self.stream_hop_len = int(self.hp.audio.sample_rate // 2)       # 8000

        # Mask-spectrogram slicing parameters (keep original behavior)
        self.mask_window_frames = 101
        self.mask_hop_frames = 50

        # Output overlap-add write region within each 2s frame
        self.write_start = 2000
        self.write_end = 14000

    def _safe_normalize(self, x: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(x)) if x.size else 0.0
        denom = max(max_val, 1e-8)
        return x / denom

    def _align_and_match_length(
        self, recorded: np.ndarray, reference: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Align `recorded` to `reference` using cross-correlation over 2 seconds.

        Returns normalized, length-matched arrays.
        Raises ValueError if alignment offset is invalid.
        """
        sr = int(self.hp.audio.sample_rate)
        rec_head = recorded[:2*sr]
        ref_head = reference[:2*sr]
        cc = correlate(rec_head, ref_head)
        offset = np.argmax(cc) - len(cc) // 2
        if offset <= 0:
            raise ValueError("Detected non-positive start offset for recorded data")
        rec_aligned = recorded[offset:]

        # Match lengths
        if len(rec_aligned) < len(reference):
            ref_matched = reference[: len(rec_aligned)]
        elif len(reference) < len(rec_aligned):
            pad = len(rec_aligned) - len(reference)
            ref_matched = np.pad(reference, (0, pad), mode="constant")
        else:
            ref_matched = reference

        # Normalize to prevent scale issues
        return self._safe_normalize(rec_aligned), self._safe_normalize(ref_matched)

    def _validate_audio_array(self, x: np.ndarray, name: str) -> np.ndarray:
        """Ensure input is a 1-D float32 numpy array; cast if needed."""
        if not isinstance(x, np.ndarray):
            x = np.asarray(x)
        if x.ndim != 1:
            raise ValueError(f"{name} must be a 1-D numpy array, got shape {x.shape}")
        if x.dtype != np.float32:
            x = x.astype(np.float32, copy=False)
        return x

    @torch.no_grad()
    def forward(self, recorded: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Run inference and return the enhanced/filtered waveform.

        - Aligns recorded audio to reference
        - Predicts a magnitude mask from TTS spectrogram
        - Processes recorded audio in 2s frames with 50% overlap
        - Overlap-adds a centered region per frame into the final output
        """
        recorded = self._validate_audio_array(recorded, "recorded")
        reference = self._validate_audio_array(reference, "reference")

        rec_data, ref_data = self._align_and_match_length(recorded, reference)

        # Prepare TTS spectrogram for the mask estimator
        ref_mag_np = self.audio.wav2spec(ref_data)[0]  # [time, freq], normalized
        ref_mag = torch.from_numpy(ref_mag_np).float().unsqueeze(0).to(self.device)

        # Predict mask using the provided model
        est_mask = self.model(ref_mag).squeeze().detach().cpu().numpy()  # [time, freq] or [freq, time]
        
        # Compute the spectrogram of the recorded signal
        rec_stft = self.audio.stft(rec_data)
        rec_mag = (self.audio.amp_to_db(1e-5 + np.abs(rec_stft)) - self.hp.audio.ref_level_db) / -self.hp.audio.min_level_db + 1.0
        rec_phase = np.angle(rec_stft)

        # Estimate the magnitude spectrogram of the target signal
        # using the full estimated mask
        # est_mag_full = np.clip(rec_mag - est_mask.T, a_min=0.0, a_max=1.0)
        # est_mag_full = self.audio.db_to_amp(-self.hp.audio.min_level_db * (est_mag_full - 1.0) + self.hp.audio.ref_level_db)
        # est_mag_full[est_mag_full >= 1e-5] -= 1e-5
        # est_mag_full[est_mag_full < 1e-5] = 0
        # output = self.audio.istft(est_mag_full, rec_phase)

        
        # Frame the recorded signal into 2s frames with 50% overlap
        output = np.zeros(len(rec_data), dtype=np.float32)
        stream_input = librosa.util.frame(
            rec_data, frame_length=self.stream_frame_len, hop_length=self.stream_hop_len
        )  # shape [frame_length, num_frames]

        for i in range(stream_input.shape[1]):
            frame = np.copy(stream_input[:, i])
            frame = self._safe_normalize(frame)

            # STFT of current frame
            mix = stream_input[:, i]
            mix_stft = self.audio.stft(mix)
            mix_mag = (self.audio.amp_to_db(1e-5 + np.abs(mix_stft)) - self.hp.audio.ref_level_db) / -self.hp.audio.min_level_db + 1.0
            mix_phase = np.angle(mix_stft)

            # Slice the mask for this frame and estimate magnitude
            t0 = i * self.mask_hop_frames
            t1 = t0 + self.mask_window_frames
            est_mag = np.clip(mix_mag - est_mask.T[:, t0:t1], a_min=0.0, a_max=1.0)
            est_mag = self.audio.db_to_amp(-self.hp.audio.min_level_db * (est_mag - 1.0) + self.hp.audio.ref_level_db)

            # Numerical floor to avoid tiny negatives
            est_mag[est_mag >= 1e-5] -= 1e-5
            est_mag[est_mag < 1e-5] = 0

            # iSTFT to waveform and overlap-add normalized center portion
            est_sig = self.audio.istft(est_mag, mix_phase)

            # Guard against empty or silent centers
            center = est_sig[self.write_start : self.write_end]
            if center.size and np.max(np.abs(est_sig[4000 : 4000 + 8000])) != 0:
                norm_center = center / max(np.max(np.abs(center)), 1e-8)
                start = self.stream_hop_len * i + self.write_start
                end = self.stream_hop_len * i + self.write_end
                output[start:end] = norm_center.astype(np.float32)

        return output

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--hp_file", type=str, required=True, help="Path to hyperparameter file")
    parser.add_argument("--ckpt_file", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--recorded_file", type=str, required=True, help="Path to recorded/noisy input WAV file")
    parser.add_argument("--reference_file", type=str, required=True, help="Path to reference/guide input WAV file")
    parser.add_argument("--output_file", type=str, required=True, help="Path to output enhanced WAV file")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device string (e.g., 'cpu', 'cuda:0')")
    args = parser.parse_args()

    # Load hyperparameters
    from utils.hparams import HParam
    hp = HParam(args.hp_file)

    # Load model
    model = VoiceFilter(hp)
    model.load_state_dict(torch.load(args.ckpt_file, map_location="cpu")["model_state_dict"])
    model.eval()

    # Create inference pipeline
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pipeline = InferencePipeline(model, hp, device=device).to(device)

    # Load input audio files
    rec_data, rec_sr = sf.read(args.recorded_file)
    ref_data, ref_sr = sf.read(args.reference_file)
    if rec_sr != hp.audio.sample_rate or ref_sr != hp.audio.sample_rate:
        raise ValueError(f"Input audio sample rates must match hp.audio.sample_rate={hp.audio.sample_rate}")

    # Run inference
    enhanced = pipeline(rec_data, ref_data)

    # Save output audio file
    sf.write(args.output_file, enhanced, hp.audio.sample_rate)
    print(f"Enhanced audio saved to {args.output_file}")