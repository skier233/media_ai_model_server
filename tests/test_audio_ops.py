"""lib.utils.audio_ops reproduces the torchaudio ops the audio models were trained on.

The equivalence tests run only where torchaudio is importable (it is no longer
a dependency); the rest exercise shape and sanity properties on their own.
"""
import math

import pytest
import torch

from lib.utils.audio_ops import MelSpectrogram, melscale_fbanks, resample

try:
    import torchaudio  # noqa: F401
    HAVE_TORCHAUDIO = True
except Exception:  # ImportError, or the CUDA-mismatch RuntimeError
    HAVE_TORCHAUDIO = False

requires_torchaudio = pytest.mark.skipif(not HAVE_TORCHAUDIO, reason="torchaudio not importable")

# The exact configurations used by lib/model/audio_preprocessor.py.
FBANK_KW = dict(sample_rate=16000, n_fft=400, win_length=400, hop_length=160, n_mels=80, power=2.0,
                window_fn=torch.hamming_window)
MEL_KW = dict(sample_rate=16000, n_fft=400, hop_length=160, n_mels=128, power=2.0)


def _tone(seconds=1.0, sr=16000, channels=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * sr)) / sr
    sig = 0.5 * torch.sin(2 * math.pi * 440 * t) + 0.1 * torch.randn(len(t), generator=g)
    return sig.repeat(channels, 1)


# ── Standalone behaviour ─────────────────────────────────────────────

def test_resample_identity_when_rates_match():
    x = _tone()
    assert resample(x, 16000, 16000) is x


@pytest.mark.parametrize("orig,new", [(16000, 44100), (44100, 16000), (48000, 16000)])
def test_resample_output_length(orig, new):
    x = _tone(sr=orig)
    y = resample(x, orig, new)
    assert y.shape == (1, math.ceil(x.shape[-1] * new / orig))


def test_resample_preserves_leading_dims():
    x = torch.randn(2, 3, 16000)
    assert resample(x, 16000, 8000).shape == (2, 3, 8000)


def test_resample_round_trip_keeps_signal():
    # A band-limited tone survives 16k -> 44.1k -> 16k; broadband noise would
    # legitimately lose energy near Nyquist to the anti-alias filter.
    t = torch.arange(32000) / 16000
    x = (0.5 * torch.sin(2 * math.pi * 440 * t))[None]
    y = resample(resample(x, 16000, 44100), 44100, 16000)
    margin = 400  # filter edge effects
    assert torch.allclose(x[..., margin:-margin], y[..., margin:-margin], atol=1e-3)


def test_resample_rejects_int_input():
    with pytest.raises(TypeError):
        resample(torch.zeros(1, 100, dtype=torch.int16), 16000, 8000)


def test_melspectrogram_shapes():
    x = _tone()
    assert MelSpectrogram(**FBANK_KW)(x).shape == (1, 80, 1 + 16000 // 160)
    assert MelSpectrogram(**MEL_KW)(x).shape == (1, 128, 1 + 16000 // 160)
    assert MelSpectrogram(**MEL_KW)(x.squeeze(0)).shape == (128, 1 + 16000 // 160)


def test_melspectrogram_is_non_negative_power():
    mel = MelSpectrogram(**MEL_KW)(_tone())
    assert (mel >= 0).all()
    assert mel.sum() > 0


def test_melscale_fbanks_shape_and_coverage():
    fb = melscale_fbanks(201, 0.0, 8000.0, 80, 16000)
    assert fb.shape == (201, 80)
    assert (fb.max(dim=0).values > 0).all()


def test_melspectrogram_moves_with_module_device():
    m = MelSpectrogram(**MEL_KW)
    m.to("cpu")
    assert m.window.device.type == "cpu" and m.fb.device.type == "cpu"


# ── Equivalence with torchaudio ──────────────────────────────────────

@requires_torchaudio
@pytest.mark.parametrize("orig,new", [(16000, 44100), (44100, 16000), (48000, 16000), (22050, 16000)])
def test_resample_matches_torchaudio(orig, new):
    import torchaudio.functional as F
    x = _tone(seconds=1.5, sr=orig, channels=2)
    ours, theirs = resample(x, orig, new), F.resample(x, orig, new)
    assert ours.shape == theirs.shape
    assert torch.equal(ours, theirs)


@requires_torchaudio
def test_resample_kaiser_matches_torchaudio():
    import torchaudio.functional as F
    x = _tone(sr=44100)
    kw = dict(resampling_method="sinc_interp_kaiser", lowpass_filter_width=64, rolloff=0.9475937167399596)
    assert torch.equal(resample(x, 44100, 16000, **kw), F.resample(x, 44100, 16000, **kw))


@requires_torchaudio
@pytest.mark.parametrize("kw", [FBANK_KW, MEL_KW,
                                dict(sample_rate=22050, n_fft=1024, hop_length=256, n_mels=64, norm="slaney",
                                     mel_scale="slaney", f_min=20.0, f_max=8000.0),
                                dict(sample_rate=16000, n_fft=512, power=1.0, normalized=True, center=False)])
def test_melspectrogram_matches_torchaudio(kw):
    import torchaudio.transforms as T
    x = _tone(channels=2)
    ours, theirs = MelSpectrogram(**kw)(x), T.MelSpectrogram(**kw)(x)
    assert ours.shape == theirs.shape
    assert torch.equal(ours, theirs)


@requires_torchaudio
def test_melscale_fbanks_matches_torchaudio():
    import torchaudio.functional as F
    for args in [(201, 0.0, 8000.0, 80, 16000), (513, 0.0, 11025.0, 128, 22050, "slaney", "slaney")]:
        assert torch.equal(melscale_fbanks(*args), F.melscale_fbanks(*args))


@requires_torchaudio
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_matches_torchaudio_on_cuda():
    import torchaudio.functional as F
    import torchaudio.transforms as T
    x = _tone(sr=44100).cuda()
    assert torch.equal(resample(x, 44100, 16000), F.resample(x, 44100, 16000))
    x16 = _tone().cuda()
    assert torch.equal(MelSpectrogram(**FBANK_KW).cuda()(x16), T.MelSpectrogram(**FBANK_KW).cuda()(x16))
