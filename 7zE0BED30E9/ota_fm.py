#!/usr/bin/env python3
"""
ota_fm.py - a real over-the-air FM broadcast toolkit (receive-only on air).

Commands
  demo        Modulate a test signal, push it through a noisy channel, demodulate it,
              and print audio quality vs. carrier-to-noise. No hardware needed.
  modulate    Turn a WAV file into a complex baseband FM file (for testing offline).
  demod       Demodulate a recorded IQ file (cf32 or RTL-SDR cu8) to WAV.
  listen      Tune an RTL-SDR dongle to a station and play it live (or save to WAV).
  scan        Scan the FM band with an RTL-SDR and list the strongest stations.

Everything is built on one streaming FMReceiver class, so the code that plays a
live station is the same code that the demo tests.
"""
import argparse
import sys
import time

import numpy as np
from scipy import signal
from scipy.io import wavfile

RF_FS = 240_000      # complex baseband rate after channel filtering
AUDIO_FS = 48_000    # audio output rate
DEV = 75_000         # broadcast FM peak deviation (Hz)


# --------------------------------------------------------------------------
# Receiver
# --------------------------------------------------------------------------
class FMReceiver:
    """Streaming mono FM demodulator. Feed it IQ chunks, get audio chunks.

    Pipeline: channel low-pass -> decimate -> phase discriminator ->
              15 kHz audio low-pass -> de-emphasis -> decimate to 48 kHz.
    Chunk length must be a multiple of fs_in / 240000.
    """

    def __init__(self, fs_in=RF_FS, deemph_us=75.0):
        if fs_in % RF_FS:
            raise ValueError(f"input rate must be a multiple of {RF_FS}")
        self.dec = fs_in // RF_FS
        self.chan = signal.firwin(129, 100e3, fs=fs_in) if self.dec > 1 else None
        self.chan_zi = np.zeros(128, dtype=complex)
        self.prev = 1 + 0j
        self.lp = signal.firwin(101, 15e3, fs=RF_FS)
        self.lp_zi = np.zeros(100)
        a = np.exp(-1.0 / (RF_FS * deemph_us * 1e-6))
        self.de_b, self.de_a = [1 - a], [1, -a]
        self.de_zi = np.zeros(1)
        self.step = RF_FS // AUDIO_FS

    def process(self, iq):
        x = np.asarray(iq, dtype=np.complex128)
        if self.dec > 1:
            x, self.chan_zi = signal.lfilter(self.chan, 1.0, x, zi=self.chan_zi)
            x = x[:: self.dec]
        x = np.concatenate(([self.prev], x))
        self.prev = x[-1]
        d = np.angle(x[1:] * np.conj(x[:-1])) * RF_FS / (2 * np.pi * DEV)
        self.last_mpx = d   # full multiplex (stereo + RDS) at 240 kS/s, 1.0 = 75 kHz deviation
        d, self.lp_zi = signal.lfilter(self.lp, 1.0, d, zi=self.lp_zi)
        d, self.de_zi = signal.lfilter(self.de_b, self.de_a, d, zi=self.de_zi)
        return d[:: self.step].astype(np.float32)


# --------------------------------------------------------------------------
# Transmitter model (writes samples to a file; it never touches a radio)
# --------------------------------------------------------------------------
def fm_modulate(audio, deemph_us=75.0, level=0.8):
    """Mono audio at 48 kHz -> complex baseband FM at 240 kHz."""
    m = signal.resample_poly(audio, RF_FS // AUDIO_FS, 1)
    a = np.exp(-1.0 / (RF_FS * deemph_us * 1e-6))
    m = signal.lfilter([1, -a], [1 - a], m)           # pre-emphasis
    m = np.clip(m * level, -1, 1)
    phase = 2 * np.pi * DEV * np.cumsum(m) / RF_FS
    return np.exp(1j * phase).astype(np.complex64)


def awgn(iq, cnr_db, rng):
    sigma = np.sqrt(np.mean(np.abs(iq) ** 2) / 10 ** (cnr_db / 10) / 2)
    n = sigma * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    return iq + n


def audio_snr(ref, out):
    """Align out to ref, then return SNR (dB) of out relative to ref."""
    c = signal.correlate(out, ref, mode="full", method="fft")
    lag = int(np.argmax(c)) - (len(ref) - 1)
    if lag > 0:
        out = out[lag:]
    else:
        ref = ref[-lag:]
    n = min(len(ref), len(out))
    edge = AUDIO_FS // 5
    ref, out = ref[edge:n - edge].astype(float), out[edge:n - edge].astype(float)
    g = np.dot(out, ref) / np.dot(ref, ref)
    err = out - g * ref
    return 10 * np.log10(np.sum((g * ref) ** 2) / (np.sum(err ** 2) + 1e-20))


def test_audio(seconds=2.0):
    t = np.arange(int(seconds * AUDIO_FS)) / AUDIO_FS
    return (0.4 * np.sin(2 * np.pi * 440 * t) + 0.4 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)


# --------------------------------------------------------------------------
# File helpers
# --------------------------------------------------------------------------
def read_wav_mono(path):
    fs, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype.kind in "iu":
        x = x / float(np.iinfo(x.dtype).max)
    x = x.astype(np.float32)
    if fs != AUDIO_FS:
        x = signal.resample_poly(x, AUDIO_FS, fs).astype(np.float32)
    return x


def write_wav(path, audio):
    peak = max(1e-9, float(np.max(np.abs(audio))))
    audio = audio / max(1.0, peak)
    wavfile.write(path, AUDIO_FS, (audio * 32767).astype(np.int16))


def read_iq(path, fmt):
    if fmt == "cu8":   # RTL-SDR raw capture (rtl_sdr -f ... out.cu8)
        raw = np.fromfile(path, dtype=np.uint8).astype(np.float32) - 127.5
        return (raw[0::2] + 1j * raw[1::2]) / 127.5
    return np.fromfile(path, dtype=np.complex64)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_demo(a):
    rng = np.random.default_rng(1)
    ref = read_wav_mono(a.wav) if a.wav else test_audio()
    iq = fm_modulate(ref)
    print("FM link test: 75 kHz deviation, 15 kHz audio, 75 us de-emphasis\n")
    print(f"{'CNR (dB)':>9} {'audio SNR (dB)':>15}  result")
    last = None
    for cnr in (40, 30, 20, 15, 12, 10, 8, 6, 4):
        out = FMReceiver().process(awgn(iq, cnr, rng))
        s = audio_snr(ref, out)
        verdict = "clean" if s > 40 else "hiss" if s > 20 else "noisy" if s > 8 else "lost"
        print(f"{cnr:>9} {s:>15.1f}  {verdict}")
        if cnr == a.cnr:
            last = out
    if a.out:
        write_wav(a.out, last if last is not None else FMReceiver().process(awgn(iq, a.cnr, rng)))
        print(f"\nWrote {a.out} at CNR {a.cnr} dB")
    print("\nNote the FM threshold: below roughly 10-12 dB the audio degrades quickly.")


def cmd_modulate(a):
    fm_modulate(read_wav_mono(a.wav)).tofile(a.out)
    print(f"Wrote {a.out} (complex64, {RF_FS} S/s). Decode it with: demod {a.out} out.wav")


def cmd_demod(a):
    iq = read_iq(a.iq, a.format)
    rx = FMReceiver(a.rate, a.deemph)
    block = rx.dec * 51200
    out = [rx.process(iq[i:i + block]) for i in range(0, len(iq) - block + 1, block)]
    write_wav(a.out, np.concatenate(out))
    print(f"Wrote {a.out}")


def open_sdr(freq_mhz, rate, gain):
    try:
        from rtlsdr import RtlSdr
    except ImportError:
        sys.exit("pyrtlsdr is not installed. Run: pip install pyrtlsdr  (and install librtlsdr)")
    sdr = RtlSdr()
    sdr.sample_rate = rate
    sdr.center_freq = freq_mhz * 1e6
    try:
        sdr.gain = float(gain)
    except ValueError:
        sdr.gain = "auto"
    return sdr


def cmd_listen(a):
    rate = 1_200_000
    sdr = open_sdr(a.freq, rate, a.gain)
    rx = FMReceiver(rate, a.deemph)
    block = rx.dec * 51200
    stream = None
    if not a.out:
        try:
            import sounddevice as sd
            stream = sd.OutputStream(samplerate=AUDIO_FS, channels=1, dtype="float32")
            stream.start()
        except Exception as e:
            sys.exit(f"No audio output ({e}). Use --out file.wav instead.")
    saved, t0 = [], time.time()
    print(f"Listening to {a.freq:.1f} MHz. Ctrl-C to stop.")
    try:
        while a.seconds is None or time.time() - t0 < a.seconds:
            iq = sdr.read_samples(block)
            audio = rx.process(iq)
            level = 20 * np.log10(np.sqrt(np.mean(np.abs(iq) ** 2)) + 1e-12)
            print(f"\rsignal {level:6.1f} dBFS  audio peak {np.max(np.abs(audio)):.2f}   ", end="", flush=True)
            if stream:
                stream.write(audio.reshape(-1, 1) * a.volume)
            else:
                saved.append(audio)
    except KeyboardInterrupt:
        pass
    finally:
        sdr.close()
        if stream:
            stream.stop()
        if saved:
            write_wav(a.out, np.concatenate(saved))
            print(f"\nSaved {a.out}")


def cmd_scan(a):
    rate = 1_024_000
    sdr = open_sdr(98.0, rate, a.gain)
    results = []
    for f in np.arange(88.1, 108.0, 0.2):
        sdr.center_freq = f * 1e6
        sdr.read_samples(32768)  # discard samples taken during retune
        x = sdr.read_samples(65536)
        spec = np.abs(np.fft.fftshift(np.fft.fft(x * np.hanning(len(x))))) ** 2
        freqs = np.fft.fftshift(np.fft.fftfreq(len(x), 1 / rate))
        p = 10 * np.log10(np.sum(spec[np.abs(freqs) < 100e3]) + 1e-12)
        results.append((f, p))
    sdr.close()
    floor = np.median([p for _, p in results])
    print(f"Noise floor ~ {floor:.1f} dB (relative). Stations above floor + {a.margin} dB:\n")
    for f, p in sorted(results, key=lambda r: -r[1]):
        if p > floor + a.margin:
            print(f"  {f:6.1f} MHz   +{p - floor:4.1f} dB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="software-only link test")
    p.add_argument("--wav", help="use your own audio instead of test tones")
    p.add_argument("--cnr", type=float, default=20, help="CNR for the saved WAV")
    p.add_argument("--out", help="save demodulated audio here")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("modulate", help="WAV -> baseband IQ file")
    p.add_argument("wav"); p.add_argument("out")
    p.set_defaults(fn=cmd_modulate)

    p = sub.add_parser("demod", help="IQ file -> WAV")
    p.add_argument("iq"); p.add_argument("out")
    p.add_argument("--rate", type=int, default=RF_FS, help="IQ sample rate (multiple of 240000)")
    p.add_argument("--format", choices=["cf32", "cu8"], default="cf32")
    p.add_argument("--deemph", type=float, default=75.0, help="75 (Americas, Philippines) or 50 (Europe)")
    p.set_defaults(fn=cmd_demod)

    p = sub.add_parser("listen", help="live RTL-SDR receiver")
    p.add_argument("freq", type=float, help="station in MHz, e.g. 101.1")
    p.add_argument("--gain", default="auto"); p.add_argument("--volume", type=float, default=0.5)
    p.add_argument("--seconds", type=float); p.add_argument("--out", help="save to WAV instead of playing")
    p.add_argument("--deemph", type=float, default=75.0)
    p.set_defaults(fn=cmd_listen)

    p = sub.add_parser("scan", help="find stations with an RTL-SDR")
    p.add_argument("--gain", default="auto"); p.add_argument("--margin", type=float, default=8.0)
    p.set_defaults(fn=cmd_scan)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
