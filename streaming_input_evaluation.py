import numpy as np
import torch
import librosa
from scipy.signal import correlate
from typing import Tuple
from utils.audio import Audio
from model.simple_map import VoiceFilter
import soundfile as sf
from os.path import join
import os,time
from utils.hparams import HParam
from models import generator
base_name = join(os.getcwd(),'HRI')
print(base_name)
checkpoint_path =join(base_name,'chkpt','chkpt_240000.pt')
config_path = join(base_name,'config','default.yaml')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = join(base_name,'cmgan','NEWEN_0.381')
hp = HParam(config_path)
audio = Audio(hp)
EPS = 1e-8
window = torch.hann_window(400).to(device)

def normalize(x,alpha=1.0):
    return x / (alpha*np.max(np.abs(x)))
def align_and_match_length(
    recorded: np.ndarray, reference: np.ndarray, duration: int=2
) -> Tuple[np.ndarray, np.ndarray]:
    """Align `recorded` to `reference` using cross-correlation over 2 seconds.

    Returns normalized, length-matched arrays.
    Raises ValueError if alignment offset is invalid.
    """
    sr = int(hp.audio.sample_rate)
    rec_head = recorded[:sr*duration]
    ref_head = reference[:sr*duration]
    cc = correlate(rec_head, ref_head)
    offset = np.argmax(cc) - len(cc) // 2
    if offset <= 0:
        ref_aligned = reference[-offset:]
        rec_aligned = recorded
    else:
        rec_aligned = recorded[offset:]
        ref_aligned = reference

    # Match lengths
    if len(rec_aligned) < len(ref_aligned):
        ref_aligned = ref_aligned[: len(rec_aligned)]
    elif len(ref_aligned) < len(rec_aligned):
        pad = len(rec_aligned) - len(ref_aligned)
        ref_aligned = np.pad(ref_aligned, (0, pad), mode="constant")
    else:
        ref_aligned = reference

    # Normalize to prevent scale issues
    return normalize(rec_aligned), normalize(ref_aligned,1.05)


def normalize_power(signal: np.ndarray) -> np.ndarray:
    """Scale the signal by its RMS power to stabilise overlap-add."""
    power = np.sqrt(np.mean(signal**2))
    if power <= EPS:
        return signal
    return signal / power
def power_compress(x):
    real = x[..., 0]
    imag = x[..., 1]
    spec = torch.complex(real, imag)
    mag = torch.abs(spec)
    phase = torch.angle(spec)
    mag = mag**0.3
    real_compress = mag * torch.cos(phase)
    imag_compress = mag * torch.sin(phase)
    return torch.stack([real_compress, imag_compress], 1)
def power_uncompress(real, imag):
    spec = torch.complex(real, imag)
    mag = torch.abs(spec)
    phase = torch.angle(spec)
    mag = mag ** (1.0 / 0.3)
    real_compress = mag * torch.cos(phase)
    imag_compress = mag * torch.sin(phase)
    return torch.stack([real_compress, imag_compress], -1)

def enhance_block_with_cmgan(
    model: torch.nn.Module,
    block: np.ndarray,
    device: torch.device,
    n_fft: int,
    hop: int,
    window: torch.Tensor,
) -> np.ndarray:
    """Enhance a single time-domain block with CMGAN."""
    energy = np.sum(block**2)
    if energy <= EPS:
        return block.copy()

    scale = np.sqrt(len(block) / (energy + EPS))
    block_tensor = torch.from_numpy(block.astype(np.float32)).float().unsqueeze(0).to(device)
    block_tensor = block_tensor * scale

    noisy_spec = torch.view_as_real(
        torch.stft(block_tensor, n_fft, hop, window=window, onesided=True, return_complex=True)
    )
    print(f'1noisy spec shape {noisy_spec.shape}')
    noisy_spec = power_compress(noisy_spec).permute(0, 1, 3, 2)
    print(f'2noisy spec shape {noisy_spec.shape}')

    est_real, est_imag = model(noisy_spec)
    est_real, est_imag = est_real.permute(0, 1, 3, 2), est_imag.permute(0, 1, 3, 2)
    est_spec_uncompress = power_uncompress(est_real, est_imag).squeeze(1)
    est_spec_uncompress = torch.complex(
        est_spec_uncompress[..., 0], est_spec_uncompress[..., 1]
    )
    est_audio = torch.istft(
        est_spec_uncompress,
        n_fft,
        hop,
        window=window,
        onesided=True,
        length=len(block),
    )

    enhanced = est_audio.squeeze(0).detach().cpu().numpy()
    return enhanced / scale

rec_dir = join( base_name,'Interruption',"Rec")
tts_dir = join( base_name,'Interruption',"TTS")
enh_dir = join( base_name,'Interruption',"Enh")
filter_dir = join(base_name,"Interruption","Filter")

with torch.no_grad():
    model = VoiceFilter(hp).cuda()
    model.load_state_dict(torch.load(checkpoint_path)["model"])
    model.eval()
    cmodel = generator.TSCNet(num_channel=128, num_features=400 // 2 + 1, module="conformer").to(device)
    cmgan_state = torch.load(model_path, map_location=device)
    cmodel.load_state_dict(cmgan_state)
    cmodel.eval()
    for name in os.listdir(rec_dir):
        if name.endswith(".wav"):
            print(f'Start processing {name}')
            enh_path = join(enh_dir,name.replace('record','enh'))
            filter_path = join(filter_dir,name.replace('record','filter'))
            
            rec_data, rec_sr = librosa.load(join(rec_dir,name),sr=None)
            ref_data, ref_sr = librosa.load(join(tts_dir,name.replace('record','tts')),sr=None)
            ref_data = librosa.resample(ref_data,orig_sr=ref_sr,target_sr=rec_sr)
            rec_data,ref_data = align_and_match_length(rec_data,ref_data)
            stime = time.time()    
            ref_mag = torch.from_numpy(audio.wav2spec(ref_data)[0]).cuda().float().unsqueeze(0)
            est_mask = model(ref_mag)
            est_mask = est_mask.squeeze().cpu().detach().numpy().T
            print(f"Mask with shape {est_mask.shape} estimation time: {time.time()-stime:.3f} seconds")
            output=np.zeros(len(rec_data))
            enhanced = np.zeros(len(rec_data))
            stream_input = librosa.util.frame(rec_data, frame_length=int(2.4*rec_sr), hop_length=rec_sr//2)

                
            for i in range(stream_input.shape[1]):
                input = stream_input[:,i]/(np.max(stream_input[:,i])).copy()
                mix_mag,mix_phase = (audio.amp_to_db(1e-5+np.abs(audio.stft(input)))-hp.audio.ref_level_db)/-hp.audio.min_level_db+1.0,np.angle(audio.stft(input))
                est_mag = np.clip(mix_mag-est_mask[:,i*50:i*50+mix_mag.shape[1]],a_min=0.0,a_max=1.0)
                est_mag  = audio.db_to_amp(-hp.audio.min_level_db*(est_mag-1.0)+ hp.audio.ref_level_db)
                est_mag-=1e-5
                est_mag[est_mag<0] =0

                est_sig = audio.istft(est_mag,mix_phase)
                if np.max(est_sig[4000:8000+4000])!=0:
                    filtered_block = est_sig[2000:-2000]/np.max(est_sig[2000:-2000])
                    output[i*rec_sr//2:i*rec_sr//2+len(filtered_block)] += filtered_block
                    filtered_block = normalize_power(filtered_block).astype(np.float32)
                    print(f'Filtered Block shape {filtered_block.shape}')
                    enhanced_block = enhance_block_with_cmgan(
                        model, filtered_block, device, 400, 160, window
                    )
                    enhanced[i*rec_sr//2:i*rec_sr//2+len(enhanced_block)] += enhanced_block
            sf.write(join(enh_dir,name.replace('record','enh')),enhanced,hp.audio.sample_rate)
            sf.write(join(filter_dir,name.replace('record','filter')),output,hp.audio.sample_rate)
            print(f"Processing {name} done!")
            print(f"Enhancement time: {time.time()-stime:.3f} seconds")