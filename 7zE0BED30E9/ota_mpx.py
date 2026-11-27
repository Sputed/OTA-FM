"""
ota_mpx.py - what makes a broadcast FM signal a real broadcast signal.

Encoder side (used by the broadcaster)
  StationEncoder  stereo audio -> limiter -> pre-emphasis -> multiplex (L+R, 19 kHz pilot,
                  38 kHz L-R, 57 kHz RDS) -> frequency modulation
  RdsEncoder      station name (PS), scrolling RadioText (RT), programme type, PI code

Decoder side (used by `inspect` and the self-test, works on whole recordings)
  decode_stereo   multiplex -> stereo audio
  decode_rds      multiplex -> station name, RadioText, PI code

Deviation budget (1.0 = 75 kHz): audio 0.85 + pilot 0.09 + RDS 0.03 = 0.97.
"""
import numpy as np
from scipy import signal

RF_FS = 240_000
AUDIO_FS = 48_000
DEV = 75_000
UP = RF_FS // AUDIO_FS
PILOT_HZ = 19_000
LEVEL_AUDIO, LEVEL_PILOT, LEVEL_RDS = 0.85, 0.09, 0.03
CHIP_RATE = 2375                      # 1187.5 bit/s, two chips per bit
OFFSET = {"A": 0x0FC, "B": 0x198, "C": 0x168, "Cp": 0x350, "D": 0x1B4}
POLY = 0x5B9                          # x^10+x^8+x^7+x^5+x^4+x^3+1
TWO_PI = 2 * np.pi


def crc10(w16):
    reg = w16 << 10
    for i in range(25, 9, -1):
        if reg & (1 << i):
            reg ^= POLY << (i - 10)
    return reg & 0x3FF


def make_block(word, off):
    return (word << 10) | (crc10(word) ^ OFFSET[off])


def pilot_phase(n):
    """Pilot phase for integer sample indices (exact, no drift)."""
    return TWO_PI * ((n * PILOT_HZ) % RF_FS) / RF_FS


def _clean(s):
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in s)


# --------------------------------------------------------------------------
# RDS encoder
# --------------------------------------------------------------------------
class RdsEncoder:
    def __init__(self, pi=0x1234, ps="RADIO", rt="", pty=10, stereo=True):
        self.pi, self.pty, self.stereo = pi & 0xFFFF, pty & 31, stereo
        self.ps = _clean(ps)[:8].ljust(8)
        self.ab, self.rt_text, self.rt_s = 0, None, ""
        self.set_rt(rt)
        self.n, self.base, self.prev = 0, 0, 0
        self.chips = np.zeros(0, np.int8)
        self.ps_seg = self.rt_seg = self.flip = 0

    def set_rt(self, rt):
        rt = _clean(rt)[:64]
        if rt == self.rt_text:
            return
        self.rt_text, self.ab = rt, self.ab ^ 1        # A/B flag toggles when text changes
        s = (rt + "\r") if 0 < len(rt) < 64 else rt
        self.rt_s = s.ljust((len(s) + 3) // 4 * 4)
        self.rt_seg = 0

    def _group(self):
        self.flip ^= 1
        if self.flip or not self.rt_s:                   # group 0A: station name
            seg, self.ps_seg = self.ps_seg, (self.ps_seg + 1) % 4
            di = 1 if (seg == 3 and self.stereo) else 0  # stereo flag rides on segment 3
            b = (self.pty << 5) | (1 << 3) | (di << 2) | seg
            c1, c2 = self.ps[2 * seg:2 * seg + 2]
            return [(self.pi, "A"), (b, "B"), (0xCDCD, "C"), ((ord(c1) << 8) | ord(c2), "D")]
        seg, self.rt_seg = self.rt_seg, (self.rt_seg + 1) % (len(self.rt_s) // 4)   # group 2A: RadioText
        b = (2 << 12) | (self.pty << 5) | (self.ab << 4) | seg
        t = self.rt_s[4 * seg:4 * seg + 4]
        return [(self.pi, "A"), (b, "B"), ((ord(t[0]) << 8) | ord(t[1]), "C"), ((ord(t[2]) << 8) | ord(t[3]), "D")]

    def _extend(self):
        chips = []
        for word, off in self._group():
            v = make_block(word, off)
            for k in range(25, -1, -1):
                bit = ((v >> k) & 1) ^ self.prev        # differential coding
                self.prev = bit
                chips += [1, -1] if bit else [-1, 1]    # biphase
        self.chips = np.concatenate([self.chips, np.array(chips, np.int8)])

    def modulate(self, count):
        """57 kHz BPSK subcarrier for the next `count` samples (unit amplitude)."""
        n = self.n + np.arange(count, dtype=np.int64)
        idx = (n * CHIP_RATE) // RF_FS
        while self.base + len(self.chips) <= idx[-1]:
            self._extend()
        frac = ((n * CHIP_RATE) % RF_FS) / RF_FS
        bb = self.chips[idx - self.base] * np.sin(np.pi * frac)       # half-sine shaped chips
        drop = int(idx[0] - self.base)
        self.chips, self.base = self.chips[drop:], self.base + drop
        self.n += count
        return bb * np.cos(TWO_PI * ((n * 3 * PILOT_HZ) % RF_FS) / RF_FS)


# --------------------------------------------------------------------------
# Station encoder: audio -> FM
# --------------------------------------------------------------------------
class StationEncoder:
    def __init__(self, ps="RADIO", pi=0x1234, rt="", pty=10, stereo=True, gain_db=0.0, deemph_us=75.0):
        self.stereo, self.gain = stereo, 10 ** (gain_db / 20)
        self.lp = signal.firwin(255, 15e3, fs=AUDIO_FS)
        self.lp_zi = np.zeros((254, 2))
        self.up = signal.firwin(101, 16e3, fs=RF_FS) * UP
        self.up_zi = np.zeros((100, 2))
        a = np.exp(-1.0 / (RF_FS * deemph_us * 1e-6))
        self.pe_b, self.pe_a, self.pe_zi = [1, -a], [1 - a], np.zeros((1, 2))
        self.n, self.ph = 0, 0.0
        self.rds = RdsEncoder(pi, ps, rt, pty, stereo)

    @staticmethod
    def limit(x, knee=0.8):
        a = np.abs(x)
        return np.where(a > knee, np.sign(x) * (knee + (1 - knee) * np.tanh((a - knee) / (1 - knee))), x)

    def process(self, st):
        """st: float array (n, 2) at 48 kHz -> complex FM at 240 kHz."""
        x = self.limit(st.astype(np.float64) * self.gain)
        x, self.lp_zi = signal.lfilter(self.lp, 1.0, x, axis=0, zi=self.lp_zi)
        z = np.zeros((len(x) * UP, 2))
        z[::UP] = x
        z, self.up_zi = signal.lfilter(self.up, 1.0, z, axis=0, zi=self.up_zi)
        z, self.pe_zi = signal.lfilter(self.pe_b, self.pe_a, z, axis=0, zi=self.pe_zi)   # pre-emphasis
        z = np.clip(z, -1, 1)
        left, right = z[:, 0], z[:, 1]
        n = self.n + np.arange(len(z), dtype=np.int64)
        th = pilot_phase(n)
        mpx = LEVEL_AUDIO * ((left + right) / 2)
        if self.stereo:
            mpx += LEVEL_AUDIO * ((left - right) / 2) * np.sin(2 * th) + LEVEL_PILOT * np.sin(th)
        mpx += LEVEL_RDS * self.rds.modulate(len(z))
        self.n += len(z)
        ph = self.ph + TWO_PI * DEV * np.cumsum(mpx) / RF_FS
        self.ph = ph[-1] % TWO_PI
        return np.exp(1j * ph)


# --------------------------------------------------------------------------
# Decoders (batch)
# --------------------------------------------------------------------------
def decode_stereo(mpx, deemph_us=75.0):
    """Multiplex at 240 kS/s -> (n, 2) stereo audio at 48 kHz."""
    bp = signal.firwin(1201, [18.5e3, 19.5e3], pass_zero=False, fs=RF_FS)
    th = np.angle(signal.hilbert(signal.fftconvolve(mpx, bp, "same"))) + np.pi / 2   # pilot = sin(th)
    lp = signal.firwin(255, 15e3, fs=RF_FS)
    m = signal.fftconvolve(mpx, lp, "same") / LEVEL_AUDIO
    s = signal.fftconvolve(mpx * np.sin(2 * th) * 2, lp, "same") / LEVEL_AUDIO
    a = np.exp(-1.0 / (RF_FS * deemph_us * 1e-6))
    out = [signal.lfilter([1 - a], [1, -a], ch)[::UP] for ch in (m + s, m - s)]
    return np.stack(out, axis=1).astype(np.float32)


def _find_groups(bits):
    """Find CRC-valid RDS groups in a differentially decoded bit array."""
    def word(i):
        v = 0
        for b in bits[i:i + 26]:
            v = (v << 1) | int(b)
        return v

    def ok(i, names):
        if i + 26 > len(bits):
            return None
        w = word(i)
        for nm in names:
            if (crc10(w >> 10) ^ (w & 0x3FF)) == OFFSET[nm]:
                return w >> 10
        return None

    for start in range(0, min(len(bits) - 104, 520)):
        if ok(start, ["A"]) is None or ok(start + 26, ["B"]) is None:
            continue
        groups, i = [], start
        while i + 104 <= len(bits):
            blk = [ok(i, ["A"]), ok(i + 26, ["B"]), ok(i + 52, ["C", "Cp"]), ok(i + 78, ["D"])]
            if None in blk:
                break
            groups.append(blk)
            i += 104
        if len(groups) >= 3:
            return groups
    return []


def decode_rds(mpx):
    """Recover RDS from a recording. Returns dict(pi, ps, rt, groups) or None."""
    n = np.arange(len(mpx))
    x = mpx * np.cos(TWO_PI * ((n * 3 * PILOT_HZ) % RF_FS) / RF_FS)
    x = signal.fftconvolve(x, signal.firwin(401, 4000, fs=RF_FS), "same")
    plen = 101
    y = signal.fftconvolve(x, np.sin(np.pi * (np.arange(plen) + 0.5) / plen), "full")
    period = RF_FS / CHIP_RATE
    nchips = int((len(x) - 2 * plen) / period)
    k = np.arange(nchips)
    trials = []
    for tau in range(plen):
        c = y[np.round(tau + k * period).astype(int) + plen - 1]
        trials.append((np.mean(np.abs(c)), tau, c))
    for _, _, c in sorted(trials, key=lambda t: -t[0])[:6]:
        for a in (0, 1):
            pairs = (len(c) - a) // 2
            b = (c[a:a + 2 * pairs:2] > c[a + 1:a + 2 * pairs:2]).astype(np.uint8)
            groups = _find_groups(b[1:] ^ b[:-1])
            if groups:
                return _parse(groups)
    return None


def _parse(groups):
    ps, rt, pi, ab = [" "] * 8, [" "] * 64, groups[0][0], None
    for a, b, c, d in groups:
        gt, ver = (b >> 12) & 15, (b >> 11) & 1
        if gt == 0 and ver == 0:
            seg = b & 3
            ps[2 * seg:2 * seg + 2] = [chr((d >> 8) & 127), chr(d & 127)]
        elif gt == 2 and ver == 0:
            seg = b & 15
            if ab is not None and ((b >> 4) & 1) != ab:
                rt = [" "] * 64                      # A/B flag toggled: new text, clear the buffer
            ab = (b >> 4) & 1
            rt[4 * seg:4 * seg + 4] = [chr((c >> 8) & 127), chr(c & 127), chr((d >> 8) & 127), chr(d & 127)]
    text = "".join(rt)
    text = text.split("\r")[0] if "\r" in text else text.rstrip()
    return {"pi": pi, "ps": "".join(ps), "rt": text, "groups": len(groups)}
