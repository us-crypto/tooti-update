"""Makes one pack of finished sounds: python make.py de-3 | de-pod | fa-0"""
import json, os, subprocess, sys, time, zipfile
import numpy as np, sherpa_onnx

pack = sys.argv[1]
only = int(sys.argv[2]) if len(sys.argv) > 2 else None
lang, which = pack.split('-')
PART = '-words1'  # an extra part: only the new lines, next to the first packs
data = json.load(open('lines.json'))[lang]
M = os.environ.get('MODELS', 'models/')


def key(parts):
    """The same name as the app gives a line (cloudVoiceLogic.ts speechKey), over UTF-16 units."""
    u = '\x01'.join(parts).encode('utf-16-le')
    h1, h2 = 0x811C9DC5, 0x01000193
    for i in range(len(u) // 2):
        c = u[2 * i] | u[2 * i + 1] << 8
        h1 = ((h1 ^ c) * 16777619) & 0xFFFFFFFF
        h2 = (((h2 ^ c) & 0xFFFFFFFF) * 2246822519 & 0xFFFFFFFF) + i
    def b36(n):
        s = ''
        while True:
            n, r = divmod(n, 36)
            s = '0123456789abcdefghijklmnopqrstuvwxyz'[r] + s
            if not n:
                return s
    return b36(h1) + b36(h2 & 0xFFFFFFFF)


T = os.cpu_count() or 2
if lang == 'fa':
    m = sherpa_onnx.OfflineTtsModelConfig(vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=M + 'fa/model.onnx', tokens=M + 'fa/tokens.txt'), num_threads=T)
else:
    f = lambda n: M + 'hd/' + n
    m = sherpa_onnx.OfflineTtsModelConfig(supertonic=sherpa_onnx.OfflineTtsSupertonicModelConfig(
        duration_predictor=f('duration_predictor.onnx'), text_encoder=f('text_encoder.onnx'), vector_estimator=f('vector_estimator.onnx'),
        vocoder=f('vocoder.onnx'), tts_json=f('tts.json'), unicode_indexer=f('unicode_indexer.bin'), voice_style=f('voice.bin')), num_threads=T)
tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=m))


def say(sid, text, sounds, speed=1.0):
    g = sherpa_onnx.GenerationConfig()
    if sounds:
        g.sid = 0
        g.speed = speed * (0.85 if len(text.split()) < 3 else 0.95)
        g.phoneme_codepoints = [[ord(c) for c in p] for p in sounds]
    else:
        g.sid, g.speed, g.num_steps, g.extra = sid, speed, 12, {'lang': lang}
    a = tts.generate(text, g)
    return np.array(a.samples, dtype=np.float32), a.sample_rate


if lang == 'fa':
    jobs = [('0', t, s) for t, s in data['main']]
elif which == 'pod':
    jobs = [(str(s), t, None) for s, t in data['pod']]
else:
    jobs = [(which, t, None) for t in data['main']]
jobs = jobs[:only]
os.makedirs('out', exist_ok=True)
names, bad, seconds, t0 = set(), [], 0, time.time()
with zipfile.ZipFile(f'out/{pack}{PART}.zip', 'w', zipfile.ZIP_STORED) as z:
    for sid, text, sounds in jobs:
        name = key(['rv1', lang, sid, text]) + '.ogg'
        if name in names:
            sys.exit(f'two lines share the name {name}')
        for speed in (1.0, 0.95, 1.05):
            x, sr = say(int(sid), text, sounds, speed)
            sec = len(x) / sr if sr else 0
            # Silent, cut off or far too long: tried again a little differently.
            if len(x) and np.abs(x).max() > 0.05 and 0.15 < sec < 4 + len(text) * 0.35:
                break
        else:
            bad.append(text)
            continue
        names.add(name)
        seconds += sec
        pcm = (np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()
        ogg = subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 's16le', '-ar', str(sr), '-ac', '1', '-i', '-', '-map_metadata', '-1', '-c:a', 'libopus', '-b:a', '24k', '-application', 'audio', '-f', 'ogg', '-'], input=pcm, capture_output=True, check=True).stdout
        z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), ogg)
size = os.path.getsize(f'out/{pack}{PART}.zip')
print(f'{pack}: {len(names)} sounds, {seconds / 60:.0f} min of speech, {size / 1e6:.1f} MB, made in {(time.time() - t0) / 60:.0f} min, left out {len(bad)} {bad[:5]}')
if len(bad) > max(3, len(jobs) * 0.01):
    sys.exit('too many bad sounds')
