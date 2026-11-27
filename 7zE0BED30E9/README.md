# OTA-FM: a complete FM broadcast toolkit in Python

* `ota_fm.py`        receiver and tools: RTL-SDR `listen` / `scan`, `demod`, link-quality `demo`
* `ota_mpx.py`       stereo multiplex (pilot + L-R) and RDS encoder, plus decoders
* `ota_broadcast.py` the broadcaster: several channels, each with its own playlist, stereo and RDS

## Install
    pip install numpy scipy sounddevice pyrtlsdr
    ffmpeg must be on your PATH (mp3/flac/ogg files and stream URLs)
    optional, for real transmit: SoapySDR + your device module (hackrf, plutosdr)

## Verify everything (no hardware)
    python ota_broadcast.py selftest

## Run a station
    python ota_broadcast.py init stations.json     # edit: names, frequencies, playlists
    python ota_broadcast.py run stations.json --realtime --out live.cf32
    python ota_broadcast.py run stations.json --sink loopback --tune 98.1 --play   # hear it through a simulated channel
    python ota_broadcast.py inspect live.cf32 98.3 98.1 stereo.wav   # decode RDS + stereo from the recording

Station fields: `name` (RDS station name, 8 characters), `freq` (MHz), `playlist`, `shuffle`, `stereo`,
`pi` (hex RDS code), `pty` (programme type), `gain_db`, `rt` (RadioText, `{title}` = current track),
`rt_file` (RadioText read from a text file; edit it while on air to change the text).

Playlist items: files, folders, `http(s)://` stream URLs, `line:` (sound-card input) or `tone:440,1000`.

## Transmitting
    python ota_broadcast.py run stations.json --sink soapy --device driver=hackrf --tx-gain 0 --licensed
Only with a licence and an assigned frequency for every channel, into a dummy load or shielded cable unless your
licence allows an antenna. Unlicensed transmitters interfere with emergency and aviation radio. - Claude
