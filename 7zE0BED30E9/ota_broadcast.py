#!/usr/bin/env python3
"""
ota_broadcast.py - a complete multi-channel FM broadcaster (a small "headend").

Each station has its own frequency, playlist, stereo multiplex and RDS (station name and
scrolling RadioText that follows the track title). Stations are combined into one wideband
signal (2.4 MS/s, up to nine channels at 200 kHz spacing) and sent to a sink:

  file      wideband IQ file (default, always safe; --realtime paces it like a live feed)
  loopback  simulated noisy channel + receiver; --play lets you hear one station live
  soapy     a real transmitter (HackRF, PlutoSDR, ...). Needs --licensed, see below.

Playlist items: audio files and folders of them (anything ffmpeg reads: mp3, flac, ogg, wav...),
http(s) stream URLs, 'line:' (sound-card input), 'line:<device>', or 'tone:<Hz>[,<Hz right>]'.

Commands: init, run, tune, inspect, selftest.

LEGAL: transmitting on air without a licence and an assigned frequency is illegal in virtually
every country and interferes with emergency and aviation radio. The soapy sink refuses to start
without --licensed. Use a dummy load or shielded cable unless your licence allows an antenna.
"""
import argparse
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
from scipy import signal
from scipy.io import wavfile

from ota_fm import AUDIO_FS, RF_FS, FMReceiver, write_wav
from ota_mpx import StationEncoder, decode_rds, decode_stereo

FS = 2_400_000                 # wideband output rate
L = FS // RF_FS                # interpolation factor per channel (10)
BLOCK = 4800                   # 0.1 s of audio per block
BLOCK_S = BLOCK / AUDIO_FS
SPACING_MHZ, HALF_SPAN_MHZ = 0.2, 1.0
TWO_PI = 2 * np.pi
AUDIO_EXT = (".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a", ".aac", ".wma")

SAMPLE = {
    "center_mhz": 98.3,
    "stations": [
        {"name": "ALPHA FM", "freq": 98.1, "pi": "A001", "pty": 10, "stereo": True,
         "rt": "Now playing: {title}", "playlist": ["tone:440,1000"]},
        {"name": "BRAVO", "freq": 98.3, "pi": "A002", "pty": 10, "stereo": True,
         "rt": "Now playing: {title}", "playlist": ["tone:2000,3000"]},
        {"name": "CHARLIE", "freq": 98.5, "pi": "A003", "pty": 1, "stereo": False,
         "rt": "Mono news channel", "playlist": ["tone:1500"]},
    ],
}


# --------------------------------------------------------------------------
# Audio sources. Every source returns float32 stereo blocks at 48 kHz.
# --------------------------------------------------------------------------
class ToneTrack:
    def __init__(self, spec):
        hz = [round(float(h)) for h in spec.split(",")]
        self.l, self.r = hz[0], hz[-1]
        self.n = 0
        self.title = f"Test tone {self.l}" + (f"/{self.r}" if self.r != self.l else "") + " Hz"

    def read(self, n):
        t = (self.n + np.arange(n)) / AUDIO_FS
        self.n += n
        return (0.5 * np.stack([np.sin(TWO_PI * self.l * t), np.sin(TWO_PI * self.r * t)], 1)).astype(np.float32)

    def close(self):
        pass


class FfmpegTrack:
    """Any file or stream ffmpeg can read, decoded on the fly."""

    def __init__(self, src):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is needed for this source; install it and try again")
        base = os.path.splitext(os.path.basename(src.split("?")[0]))[0]
        self.title = base.replace("_", " ").replace("-", " ").strip() or src
        self.p = subprocess.Popen(["ffmpeg", "-v", "quiet", "-i", src, "-vn", "-f", "f32le",
                                   "-ac", "2", "-ar", str(AUDIO_FS), "-"],
                                  stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)

    def read(self, n):
        raw = self.p.stdout.read(n * 8)
        return np.frombuffer(raw[:len(raw) // 8 * 8], np.float32).reshape(-1, 2)

    def close(self):
        self.p.kill()
        self.p.wait()


class LineInTrack:
    """Live sound-card input (microphone, mixing desk, another player)."""

    def __init__(self, device=None):
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise RuntimeError(f"line input needs sounddevice and PortAudio ({e})")
        self.q, self.title = queue.Queue(), "Live"
        self.buf = np.zeros((0, 2), np.float32)
        self.stream = sd.InputStream(samplerate=AUDIO_FS, channels=2, dtype="float32",
                                     device=int(device) if device else None,
                                     callback=lambda d, f, t, s: self.q.put(d.copy()))
        self.stream.start()

    def read(self, n):
        while len(self.buf) < n:
            try:
                self.buf = np.concatenate([self.buf, self.q.get(timeout=0.5)])
            except queue.Empty:
                self.buf = np.concatenate([self.buf, np.zeros((n, 2), np.float32)])   # underrun: silence
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self):
        self.stream.stop()


def open_track(item):
    if item.startswith("tone:"):
        return ToneTrack(item[5:])
    if item.startswith("line:"):
        return LineInTrack(item[5:] or None)
    return FfmpegTrack(item)


def expand(items):
    out = []
    for it in items:
        if os.path.isdir(it):
            out += sorted(os.path.join(it, f) for f in os.listdir(it) if f.lower().endswith(AUDIO_EXT))
        else:
            out.append(it)
    if not out:
        raise ValueError("playlist is empty")
    return out


class Playlist:
    """Loops forever; skips tracks that fail to open; optional shuffle."""

    def __init__(self, items, shuffle=False):
        self.items, self.shuffle = expand(items), shuffle
        self.order, self.cur, self.title, self.fails = [], None, "", 0

    def _open_next(self):
        if not self.order:
            self.order = list(self.items)
            if self.shuffle:
                random.shuffle(self.order)
        item = self.order.pop(0)
        try:
            self.cur = open_track(item)
            self.title, self.fails = self.cur.title, 0
        except Exception as e:
            self.fails += 1
            print(f"\nskipping {item}: {e}", file=sys.stderr)
            if self.fails > len(self.items):
                raise RuntimeError("no playable items in playlist")

    def read(self, n):
        out, filled = np.zeros((n, 2), np.float32), 0
        while filled < n:
            if self.cur is None:
                self._open_next()
                if self.cur is None:
                    continue
            blk = self.cur.read(n - filled)
            if len(blk) == 0:
                self.cur.close()
                self.cur = None
                continue
            out[filled:filled + len(blk)] = blk
            filled += len(blk)
        return out

    def close(self):
        if self.cur:
            self.cur.close()


# --------------------------------------------------------------------------
# Stations and the wideband multiplex
# --------------------------------------------------------------------------
class Upconverter:
    """240 kHz channel -> 2.4 MS/s, shifted to its place in the band (polyphase)."""

    def __init__(self, offset_hz):
        h = signal.firwin(130, 110e3, fs=FS) * L
        self.h = [h[p::L] for p in range(L)]
        self.zi = [np.zeros(12, complex) for _ in range(L)]
        self.w, self.ph = TWO_PI * offset_hz / FS, 0.0

    def process(self, x):
        y = np.empty(len(x) * L, complex)
        for p in range(L):
            y[p::L], self.zi[p] = signal.lfilter(self.h[p], 1.0, x, zi=self.zi[p])
        ph = self.ph + self.w * np.arange(len(y))
        self.ph = (self.ph + self.w * len(y)) % TWO_PI
        return y * np.exp(1j * ph)


class Station:
    def __init__(self, cfg, center, deemph_us=75.0):
        self.cfg, self.name, self.freq = cfg, cfg["name"], float(cfg["freq"])
        self.playlist = Playlist(cfg["playlist"], cfg.get("shuffle", False))
        self.rt_tpl, self.rt_file, self.rt_mtime = cfg.get("rt", "{title}"), cfg.get("rt_file"), 0
        stereo = cfg.get("stereo", True)
        self.enc = StationEncoder(cfg["name"], int(str(cfg.get("pi", "1234")), 16), "",
                                  int(cfg.get("pty", 10)), stereo, float(cfg.get("gain_db", 0)), deemph_us)
        self.up = Upconverter((self.freq - center) * 1e6)
        self.blocks, self.rt = 0, ""

    def _radiotext(self):
        if self.rt_file and self.blocks % 10 == 0 and os.path.exists(self.rt_file):
            m = os.path.getmtime(self.rt_file)
            if m != self.rt_mtime:
                self.rt_mtime = m
                with open(self.rt_file, encoding="utf-8", errors="replace") as f:
                    return f.read().strip()
        return None if self.rt_file and os.path.exists(self.rt_file) else self.rt_tpl.format(title=self.playlist.title)

    def read_block(self):
        audio = self.playlist.read(BLOCK)
        rt = self._radiotext()
        if rt is not None and rt != self.rt:
            self.rt = rt
            self.enc.rds.set_rt(rt)
        self.blocks += 1
        return self.up.process(self.enc.process(audio))


class Broadcaster:
    def __init__(self, cfg, deemph_us=75.0):
        self.center = float(cfg["center_mhz"])
        freqs = sorted(float(s["freq"]) for s in cfg["stations"])
        if any(abs(f - self.center) > HALF_SPAN_MHZ for f in freqs):
            raise ValueError(f"stations must be within {HALF_SPAN_MHZ} MHz of the centre frequency")
        if any(b - a < SPACING_MHZ - 1e-6 for a, b in zip(freqs, freqs[1:])):
            raise ValueError(f"stations must be at least {SPACING_MHZ} MHz apart")
        self.stations = [Station(s, self.center, deemph_us) for s in cfg["stations"]]

    def read_block(self):
        out = sum(s.read_block() for s in self.stations)
        return (out / len(self.stations)).astype(np.complex64)   # headroom: peak <= 1

    def close(self):
        for s in self.stations:
            s.playlist.close()


class Tuner:
    """Pick one channel out of the wideband signal and demodulate it."""

    def __init__(self, center_mhz, station_mhz, deemph_us=75.0):
        self.w, self.ph = -TWO_PI * (station_mhz - center_mhz) * 1e6 / FS, 0.0
        self.rx = FMReceiver(FS, deemph_us)
        self.mpx = []

    def process(self, iq):
        ph = self.ph + self.w * np.arange(len(iq))
        self.ph = (self.ph + self.w * len(iq)) % TWO_PI
        audio = self.rx.process(iq * np.exp(1j * ph))
        self.mpx.append(self.rx.last_mpx.copy())
        return audio


def add_noise(iq, cnr_db, n_stations, rng):
    """Noise sized so each station's carrier-to-noise ratio is cnr_db in its own 240 kHz."""
    sigma = np.sqrt(L / n_stations ** 2 / 10 ** (cnr_db / 10) / 2)
    return iq + sigma * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def load(path):
    with open(path) as f:
        return json.load(f)


def show(b):
    print(f"Centre {b.center:.1f} MHz, {len(b.stations)} channels, {FS / 1e6:.1f} MS/s")
    for s in b.stations:
        kind = "stereo" if s.cfg.get("stereo", True) else "mono  "
        print(f"  {s.freq:6.1f} MHz  {s.name:<9} {kind}  {', '.join(s.cfg['playlist'])}")


def cmd_init(a):
    with open(a.path, "w") as f:
        json.dump(SAMPLE, f, indent=2)
    print(f"Wrote {a.path}. Replace the tone: entries with audio files, folders or stream URLs.")


def producer(b, q, stop):
    while not stop.is_set():
        blk = b.read_block()
        while not stop.is_set():
            try:
                q.put(blk, timeout=0.2)
                break
            except queue.Full:
                pass


def cmd_run(a):
    b = Broadcaster(load(a.config), a.deemph)
    show(b)
    limit = None if a.seconds is None else int(round(a.seconds / BLOCK_S))
    live = a.realtime or a.sink == "soapy" or (a.sink == "loopback" and a.play)
    out = dev = stream = player = tuner = heard = None
    if a.sink == "file":
        out = open(a.out, "wb")
        print(f"Writing wideband IQ (complex64) to {a.out}")
    elif a.sink == "loopback":
        tune = a.tune or b.stations[0].freq
        tuner, rng, heard = Tuner(b.center, tune, a.deemph), np.random.default_rng(1), []
        print(f"Loopback: simulated channel at {a.cnr} dB CNR, listening to {tune:.1f} MHz")
        if a.play:
            try:
                import sounddevice as sd
                player = sd.OutputStream(samplerate=AUDIO_FS, channels=1, dtype="float32")
                player.start()
            except (ImportError, OSError) as e:
                sys.exit(f"--play needs sounddevice and PortAudio ({e})")
    else:
        if not a.licensed:
            sys.exit("Refusing to transmit: pass --licensed to confirm you hold a licence and an "
                     "assigned frequency for every channel, and are using a dummy load or shielded setup.")
        try:
            import SoapySDR
            from SoapySDR import SOAPY_SDR_CF32, SOAPY_SDR_TX
        except ImportError:
            sys.exit("SoapySDR Python bindings not found. Install SoapySDR plus your device module.")
        dev = SoapySDR.Device(a.device)
        dev.setSampleRate(SOAPY_SDR_TX, 0, FS)
        dev.setFrequency(SOAPY_SDR_TX, 0, b.center * 1e6)
        dev.setGain(SOAPY_SDR_TX, 0, a.tx_gain)
        stream = dev.setupStream(SOAPY_SDR_TX, SOAPY_SDR_CF32)
        dev.activateStream(stream)
        print(f"TRANSMITTING at {b.center:.1f} MHz, gain {a.tx_gain} dB. Ctrl-C to stop.")

    q, stop = queue.Queue(maxsize=30), threading.Event()
    if live:
        threading.Thread(target=producer, args=(b, q, stop), daemon=True).start()
    n, underruns, t0, last_rt = 0, 0, time.monotonic(), {}
    try:
        while limit is None or n < limit:
            if live:
                try:
                    blk = q.get(timeout=BLOCK_S * 3)
                except queue.Empty:
                    blk, underruns = np.zeros(BLOCK * (RF_FS // AUDIO_FS) * L, np.complex64), underruns + 1
            else:
                blk = b.read_block()
            if out:
                blk.tofile(out)
            elif tuner is not None:
                audio = tuner.process(add_noise(blk, a.cnr, len(b.stations), rng))
                heard.append(audio)
                if player:
                    player.write((audio * a.volume).reshape(-1, 1))
            else:
                done = 0
                while done < len(blk):
                    r = dev.writeStream(stream, [blk[done:]], len(blk) - done)
                    if r.ret < 0:
                        raise RuntimeError(f"transmit error {r.ret}")
                    done += r.ret
            n += 1
            if a.realtime and not a.play and a.sink != "soapy":
                time.sleep(max(0.0, t0 + n * BLOCK_S - time.monotonic()))
            rts = {s.name: s.playlist.title for s in b.stations}
            if rts != last_rt:
                print()
                for nm, title in rts.items():
                    print(f"  {nm:<9} now playing: {title}")
                last_rt = rts
            speed = n * BLOCK_S / max(1e-9, time.monotonic() - t0)
            print(f"\r{n * BLOCK_S:7.1f} s   speed x{speed:4.1f}   underruns {underruns}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        print()
        b.close()
        if out:
            out.close()
        if heard:
            write_wav(a.out if a.out != "broadcast.cf32" else "heard.wav", np.concatenate(heard))
            print("Saved what a listener hears.")
        if player:
            player.stop()
        if dev:
            dev.deactivateStream(stream)
            dev.closeStream(stream)


def tune_file(path, center, station, deemph):
    iq = np.fromfile(path, dtype=np.complex64)
    tuner, step = Tuner(center, station, deemph), BLOCK * (RF_FS // AUDIO_FS) * L
    audio = [tuner.process(iq[i:i + step]) for i in range(0, len(iq) - step + 1, step)]
    return np.concatenate(audio), np.concatenate(tuner.mpx)


def cmd_tune(a):
    audio, _ = tune_file(a.iq, a.center, a.station, a.deemph)
    write_wav(a.out, audio)
    print(f"Wrote {a.out}")


def cmd_inspect(a):
    _, mpx = tune_file(a.iq, a.center, a.station, a.deemph)
    r = decode_rds(mpx)
    st = decode_stereo(mpx, a.deemph)
    print(f"Station {a.station:.1f} MHz")
    print(f"  RDS: PS '{r['ps']}', PI {r['pi']:04X}, RadioText '{r['rt']}' ({r['groups']} groups)" if r else "  RDS: not found")
    if a.out:
        wavfile.write(a.out, AUDIO_FS, (np.clip(st, -1, 1) * 32767).astype(np.int16))
        print(f"  Stereo audio written to {a.out}")


def tone_level(x, hz):
    x = x[AUDIO_FS // 2:]
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / AUDIO_FS)
    return 10 * np.log10(sp[np.abs(f - hz) < 30].sum() + 1e-12)


def cmd_selftest(a):
    cfg = SAMPLE
    expect = [(440, 1000), (2000, 3000), (1500, 1500)]
    seconds, results = 5, []
    b = Broadcaster(cfg)
    t0 = time.monotonic()
    wide = np.concatenate([b.read_block() for _ in range(int(seconds / BLOCK_S))])
    gen = time.monotonic() - t0
    print(f"Generated {seconds} s of 3 stereo/mono channels with RDS in {gen:.1f} s (x{seconds / gen:.1f} real time)\n")

    def decode(iq, st):
        tuner = Tuner(b.center, st["freq"])
        step = BLOCK * (RF_FS // AUDIO_FS) * L
        for i in range(0, len(iq), step):
            tuner.process(iq[i:i + step])
        mpx = np.concatenate(tuner.mpx)
        return mpx, decode_rds(mpx), decode_stereo(mpx)

    print(f"{'channel':>10} | {'separation':>10} | {'RDS name':<9} {'RadioText':<34} | result")
    ok = True
    for st, (tl, tr) in zip(cfg["stations"], expect):
        mpx, rds, audio = decode(wide, st)
        if st["stereo"]:
            sep = min(tone_level(audio[:, 0], tl) - tone_level(audio[:, 0], tr),
                      tone_level(audio[:, 1], tr) - tone_level(audio[:, 1], tl))
            good = sep > 30
            sep_s = f"{sep:.0f} dB"
        else:
            m = audio.mean(axis=1)
            good = tone_level(m, tl) - tone_level(m, 440) > 30
            sep_s = "mono"
        want_rt = st["rt"].format(title=b.stations[cfg["stations"].index(st)].playlist.title)
        good &= bool(rds) and rds["ps"].strip() == st["name"] and rds["rt"] == want_rt
        ok &= good
        print(f"{st['freq']:>7.1f} MHz | {sep_s:>10} | {(rds or {}).get('ps', '-'):<9} {(rds or {}).get('rt', '-'):<34} | {'PASS' if good else 'FAIL'}")

    rng = np.random.default_rng(2)
    mpx, rds, audio = decode(add_noise(wide, 25, 3, rng).astype(np.complex64), cfg["stations"][0])
    good = bool(rds) and rds["ps"].strip() == "ALPHA FM" and tone_level(audio[:, 0], 440) - tone_level(audio[:, 0], 1000) > 25
    ok &= good
    print(f"\nWith noise (25 dB CNR) the first station still decodes: {'PASS' if good else 'FAIL'}")

    if shutil.which("ffmpeg"):
        import tempfile
        d = tempfile.mkdtemp()
        song = os.path.join(d, "Demo_Song.mp3")
        subprocess.run(["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "sine=frequency=700:duration=2",
                        "-ac", "2", song], check=True)
        pl = Playlist([d])
        blk = pl.read(AUDIO_FS)
        good = pl.title == "Demo Song" and tone_level(blk[:, 0], 700) - tone_level(blk[:, 0], 1000) > 30
        ok &= good
        print(f"MP3 playlist via ffmpeg (title '{pl.title}'): {'PASS' if good else 'FAIL'}")
        pl.close()
    print("\nAll checks passed." if ok else "\nSome checks failed.")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init"); p.add_argument("path", nargs="?", default="stations.json"); p.set_defaults(fn=cmd_init)

    p = sub.add_parser("run"); p.add_argument("config")
    p.add_argument("--sink", choices=["file", "loopback", "soapy"], default="file")
    p.add_argument("--seconds", type=float, help="stop after this long (default: run until Ctrl-C)")
    p.add_argument("--realtime", action="store_true", help="pace output at real time (file/loopback)")
    p.add_argument("--out", default="broadcast.cf32", help="file sink: IQ file; loopback: WAV file")
    p.add_argument("--tune", type=float, help="loopback: station to listen to (MHz)")
    p.add_argument("--play", action="store_true", help="loopback: play the tuned station on the speakers")
    p.add_argument("--volume", type=float, default=0.5)
    p.add_argument("--cnr", type=float, default=25, help="loopback: carrier-to-noise in dB")
    p.add_argument("--device", default="", help="soapy: device string, e.g. driver=hackrf")
    p.add_argument("--tx-gain", type=float, default=0, help="soapy: TX gain in dB (start at 0)")
    p.add_argument("--licensed", action="store_true", help="soapy: confirm you hold a licence")
    p.add_argument("--deemph", type=float, default=75.0)
    p.set_defaults(fn=cmd_run)

    for name, fn in (("tune", cmd_tune), ("inspect", cmd_inspect)):
        p = sub.add_parser(name); p.add_argument("iq"); p.add_argument("center", type=float)
        p.add_argument("station", type=float)
        p.add_argument("out", nargs=None if name == "tune" else "?")
        p.add_argument("--deemph", type=float, default=75.0)
        p.set_defaults(fn=fn)

    sub.add_parser("selftest").set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
