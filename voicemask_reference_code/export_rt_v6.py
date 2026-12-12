"""anon_rt_v6_inference.pt  ->  <name>.vcbundle   (the only file the desktop app ever loads)

usage: python export_rt_v6.py anon_rt_v6_inference.pt rt_v6.vcbundle [--chunk N]
Needs nbmodel.py (made by extract_nbmodel.py) and stream_rt_v6.py next to it.
"""
import argparse, hashlib, io, json, math, pickle, sys, zipfile
import numpy as np, torch, torch.nn.functional as F, onnxruntime as ort
import nbmodel
from stream_rt_v6 import StreamingStep, HOP

ST = 12 / math.log(2)


def load_models(ck):
    c = ck['config']
    import stream_rt_v6
    for k, default in (('LOOKAHEAD_FRAMES', 4), ('PITCH_LOOKAHEAD_FRAMES', 0), ('VOC_LOOKAHEAD_FRAMES', 0)):
        setattr(nbmodel, k, c.get(k, default))       # v6 checkpoints have no pitch/vocoder lookahead keys
    for k in ('F0_MIN', 'F0_MAX', 'YIN_THRESHOLD', 'F0_PRIOR_HZ', 'F0_PRIOR_SD', 'STAT_DECAY', 'STAT_N0_MEAN', 'STAT_N0_VAR',
              'EN_DECAY_DB', 'EN_INIT_DB', 'RMS_PEAK_DECAY'):
        if k in c:                                   # constants must come from the checkpoint, in BOTH modules
            setattr(nbmodel, k, c[k]); setattr(stream_rt_v6, k, c[k])
    enc = nbmodel.ContentEncoder(c['CONTENT_EMBED_DIM'], c['LOOKAHEAD_FRAMES'], c['N_ATTN_LAYERS'], c['N_ATTN_HEADS'],
                                 c['N_PSEUDO_CLASSES'], conv_kernel=c['CONV_MODULE_KERNEL'] if c['USE_CONV_MODULE'] else 0)
    ad = nbmodel.FiLMAdapter(c['SPEAKER_EMBED_DIM'], c['CONTENT_EMBED_DIM'], c['NORM_DECAY'], c['NORM_N0'])
    dec = nbmodel.HiFiGANGenerator(dim=c['CONTENT_EMBED_DIM'], spk_dim=c['SPEAKER_EMBED_DIM'], rates=(8, 5, 4, 2),
                                   ch0=c['GEN_CHANNELS'], kernels=tuple(c['MRF_KERNELS']), n_harm=c['N_HARMONICS'],
                                   mrf_blocks_per_kernel=2)
    for name, m in (('content_enc', enc), ('adapter', ad), ('decoder', dec)):
        sd = dict(ck[name])
        own = m.state_dict()
        for k in list(sd):                           # old <-> new weight-norm key names
            for old, new in (('.weight_g', '.parametrizations.weight.original0'), ('.weight_v', '.parametrizations.weight.original1')):
                if k.endswith(old) and k not in own:
                    sd[k[:-len(old)] + new] = sd.pop(k)
        m.load_state_dict(sd, strict=True)
        m.eval()
    return enc, ad, dec


def make_voices(ck, per_group=16, seed=123):
    """Fixed pseudo-voices: convex mixes of 2-4 training speakers of one pitch group (notebook rules without the source test)."""
    c = ck['config']
    E = F.normalize(torch.as_tensor(ck['train_speaker_mean_embeddings']).float(), dim=-1).numpy()
    MU = np.asarray(ck['train_speaker_f0_mu'], np.float32); SD = np.asarray(ck['train_speaker_f0_sd'], np.float32)
    GR = np.asarray(ck['train_speaker_pitch_group'])
    lo, hi = c.get('PSEUDO_MIX_K', (2, 4)); pool_max = c.get('POOL_COS_MAX', 0.9)
    rs = np.random.RandomState(seed)
    emb, mu, sd, grp = [], [], [], []
    for g in np.unique(GR):
        pool = np.where(GR == g)[0]
        got, tries = 0, 0
        while got < per_group and tries < 5000:
            tries += 1
            idx = rs.choice(pool, size=min(rs.randint(lo, hi + 1), len(pool)), replace=False)
            w = rs.dirichlet(np.ones(len(idx)))
            v = (w[:, None] * E[idx]).sum(0); v /= np.linalg.norm(v) + 1e-8
            if (E @ v).max() >= pool_max and tries < 4000:
                continue
            emb.append(v); mu.append((w * MU[idx]).sum()); sd.append((w * SD[idx]).sum()); grp.append(g); got += 1
    return dict(
        emb=np.float32(emb),
        mu=np.float32(mu),
        sd=np.float32(sd),
        group=np.int64(grp),
        train_emb=np.asarray(E, dtype=np.float32),
        train_mu=MU,
        train_sd=SD,
        train_group=GR,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pt'); ap.add_argument('out'); ap.add_argument('--chunk', type=int, default=0, help='frames per block; 0 = largest valid up to 4')
    ap.add_argument('--trust-unsafe-checkpoint', action='store_true', help='allow pickle-based loading after weights_only=True fails')
    a = ap.parse_args()
    torch.manual_seed(0)
    try:
        ck = torch.load(a.pt, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError:
        if not a.trust_unsafe_checkpoint:
            raise SystemExit(
                "Safe weights-only checkpoint loading failed. Only load checkpoints you trained or trust; "
                "if you accept the risk, retry with --trust-unsafe-checkpoint."
            )
        print("WARNING: only load checkpoints you trained or trust; using unsafe pickle loading.", file=sys.stderr)
        ck = torch.load(a.pt, map_location='cpu', weights_only=False)
    assert ck['arch'] == 'rt_v6_causal', f"this adapter handles rt_v6_causal, not {ck['arch']}"
    c = ck['config']
    enc, ad, dec = load_models(ck)
    VL = dec.pre_ahead.ahead if dec.pre_ahead is not None else 0
    C = a.chunk or math.gcd(math.gcd(enc.lookahead.look, VL), 4)
    step = StreamingStep(enc, ad, dec, c['LOGF0_REF'], c['LOGF0_SCALE'], chunk=C, context=c.get('STREAM_WINDOW_FRAMES', 128),
                         pitch_lookahead=c.get('PITCH_LOOKAHEAD_FRAMES', 0)).eval()
    voices = make_voices(ck)
    N = C * HOP
    init = step.init_states()
    fixed = dict(audio=torch.zeros(1, N), noise=torch.zeros(1, N), spk=torch.from_numpy(voices['emb'][:1]),
                 mu_t=torch.from_numpy(voices['mu'][:1]), sd_t=torch.from_numpy(voices['sd'][:1]), use_gate=torch.ones(1))
    names = list(fixed) + ['s_' + n for n in step.state_names]
    onames = ['out'] + ['n_' + n for n in step.state_names]
    buf = io.BytesIO()
    torch.onnx.export(step, (*fixed.values(), *init), buf, input_names=names, output_names=onames,
                      opset_version=17, dynamo=False, do_constant_folding=True)
    onnx_bytes = buf.getvalue()

    # golden vectors + parity check (PyTorch step vs ONNX Runtime)
    sess = ort.InferenceSession(onnx_bytes, providers=['CPUExecutionProvider'])
    t = np.arange(40 * HOP) / 16000
    wav = np.float32(0.2 * np.sin(2 * np.pi * 140 * t) + 0.05 * np.random.RandomState(0).randn(len(t)))
    noise = np.float32(np.random.RandomState(1).randn(len(t)))
    ts, os_, ref, worst = init, [x.numpy() for x in init], [], 0.0
    for i in range(0, len(wav), N):
        args = dict(fixed, audio=torch.from_numpy(wav[None, i:i + N]), noise=torch.from_numpy(noise[None, i:i + N]))
        with torch.no_grad():
            r = step(*args.values(), *ts)
        o = sess.run(None, dict(zip(names, [v.numpy() for v in args.values()] + os_)))
        ts, os_ = list(r[1:]), o[1:]
        ref.append(o[0][0]); worst = max(worst, float(np.abs(o[0] - r[0].numpy()).max()))
    assert worst < 2e-3, f'ONNX does not match PyTorch (max abs err {worst})'

    manifest = {
        'bundle_version': 1, 'name': f"{ck['arch']} step {ck.get('step')}", 'arch': ck['arch'],
        'sample_rate_in': c['SAMPLE_RATE'], 'sample_rate_out': c['SAMPLE_RATE'],
        'block_in': N, 'block_out': N, 'algorithmic_delay_samples': step.delay_frames * HOP, 'warmup_blocks': 20,
        'model': 'model.onnx', 'sha256': hashlib.sha256(onnx_bytes).hexdigest(),
        'inputs': {'audio': {'role': 'audio_in', 'shape': [1, N]},
                   'noise': {'role': 'gaussian_noise', 'shape': [1, N]},
                   'spk': {'role': 'voice', 'key': 'emb', 'shape': [1, c['SPEAKER_EMBED_DIM']]},
                   'mu_t': {'role': 'voice', 'key': 'mu', 'shape': [1]},
                   'sd_t': {'role': 'voice', 'key': 'sd', 'shape': [1]},
                   'use_gate': {'role': 'param', 'default': 1.0 if c.get('USE_OUTPUT_GATE', True) else 0.0, 'shape': [1]}},
        'audio_out': 'out',
        'states': [{'in': 's_' + n, 'out': 'n_' + n, 'init': n} for n in step.state_names],
        'voice_meta': {
            'pitch_split_logf0': c.get('PITCH_SPLIT'),
            'min_pitch_shift_st': c.get('MIN_PITCH_SHIFT_ST', 3.0),
            'pitch_policy': c.get('PITCH_POLICY', 'same_gender'),
            'pseudo_mix_k': c.get('PSEUDO_MIX_K', (2, 4)),
            'source_cos_max': c.get('SOURCE_COS_MAX', 0.65),
            'pool_cos_max': c.get('POOL_COS_MAX', 0.9),
            'f0_min': c.get('F0_MIN', 65.0),
            'f0_max': c.get('F0_MAX', 450.0),
            'yin_threshold': c.get('YIN_THRESHOLD', 0.15),
            'f0_prior_hz': c.get('F0_PRIOR_HZ', 150.0),
            'f0_prior_sd': c.get('F0_PRIOR_SD', 0.12),
            'stat_decay': c.get('STAT_DECAY', 0.995),
            'stat_n0_mean': c.get('STAT_N0_MEAN', 4.0),
            'stat_n0_var': c.get('STAT_N0_VAR', 40.0),
            'en_decay_db': c.get('EN_DECAY_DB', 0.25),
            'en_init_db': c.get('EN_INIT_DB', -35.0),
            'rms_peak_decay': c.get('RMS_PEAK_DECAY', 0.995),
        },
        'golden_tolerance': 2e-3,
    }
    def npz(d):
        b = io.BytesIO(); np.savez(b, **d); return b.getvalue()
    with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_STORED) as z:
        z.writestr('manifest.json', json.dumps(manifest, indent=1))
        z.writestr('model.onnx', onnx_bytes)
        z.writestr('init_states.npz', npz({n: v.numpy() for n, v in zip(step.state_names, init)}))
        z.writestr('voices.npz', npz(voices))
        z.writestr('golden.npz', npz(dict(audio=wav, noise=noise, out=np.concatenate(ref), spk=voices['emb'][:1],
                                          mu_t=voices['mu'][:1], sd_t=voices['sd'][:1], use_gate=np.ones(1, np.float32))))
    print(f'wrote {a.out} | chunk {C} frames | algorithmic delay {step.delay_frames * HOP / c["SAMPLE_RATE"] * 1000:.0f} ms | ONNX/PyTorch max abs err {worst:.2e} | voices {len(voices["mu"])} | states {len(init)}')


if __name__ == '__main__':
    main()
