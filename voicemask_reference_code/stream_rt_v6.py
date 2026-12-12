"""Stateful (cached) single-step wrapper of the rt_v6_causal student (v6 and v6.2), exportable to ONNX.
Same idea as the notebook's StreamingContentEncoder (KV + conv-state cache), extended to the adapter and vocoder.

Contract (the only thing the host application relies on):
    out_audio, *new_states = step(audio[1,C*320], noise[1,C*320], spk[1,192], mu_t[1], sd_t[1], use_gate[1], *states)
Output is delayed by (L + extra_delay + VL)*320 samples (encoder, alignment, and vocoder lookahead). All shapes are static.

Needs the model classes + causal control-feature code of the notebook in scope: `from nbmodel import *`
(inside the notebook, delete that import and run this after the model/feature cells).
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from nbmodel import *  # noqa: F401,F403
from nbmodel import _median_filter  # noqa: F401

HOP = 320


def yin_core(fr):
    """Same maths as the notebook's _yin_core, with the FFT correlation written as a convolution (ONNX friendly).
    fr [F, 1024] -> tau [F], has [F], rms [F]."""
    tmin, tmax = int(SAMPLE_RATE / F0_MAX), int(SAMPLE_RATE / F0_MIN)
    W = fr.shape[-1] - tmax
    fr = fr - fr.mean(-1, keepdim=True)
    r = torch.cat([F.conv1d(fr[i:i + 1, None], fr[i:i + 1, None, :W])[:, 0] for i in range(fr.shape[0])], 0)
    cs = F.pad(torch.cumsum(fr.double() ** 2, -1), (1, 0))
    taus = torch.arange(tmax + 1, device=fr.device)
    e_tau = (cs[..., taus + W] - cs[..., taus]).float()
    d = (cs[..., W:W + 1].float() + e_tau - 2 * r).clamp_min(0)
    d1 = d[..., 1:]
    cmnd = d1 * torch.arange(1, tmax + 1, device=fr.device) / torch.cumsum(d1, -1).clamp_min(1e-8)
    c = cmnd[..., tmin - 1:]
    mid = (c[..., 1:-1] <= c[..., :-2]) & (c[..., 1:-1] <= c[..., 2:])
    edge = torch.zeros_like(mid[..., :1])
    cand = torch.cat([edge, mid, edge], -1) & (c < YIN_THRESHOLD)
    has = cand.any(-1)
    k = torch.where(has, cand.int().argmax(-1), c.argmin(-1))
    kk = k.clamp(1, c.shape[-1] - 2)
    g = lambda i: c.gather(-1, i[..., None])[..., 0]
    a, b, cc = g(kk - 1), g(kk), g(kk + 1)
    off = (0.5 * (a - cc) / (a - 2 * b + cc).clamp(min=1e-6)).clamp(-1, 1)
    return (kk + tmin).float() + off, has, fr.pow(2).mean(-1).sqrt()


class StreamingStep(nn.Module):
    def __init__(self, enc, adapter, dec, logf0_ref, logf0_scale=0.5, chunk=4, context=128, pitch_lookahead=0):
        super().__init__()
        self.enc, self.ad, self.dec = enc.eval(), adapter.eval(), dec.eval()
        self.C, self.W = chunk, context
        self.L = enc.lookahead.look
        self.VL = dec.pre_ahead.ahead if dec.pre_ahead is not None else 0
        if self.C <= 0:
            raise ValueError('chunk must be positive')
        self.extra_delay = (-self.VL) % self.C
        self.delay_frames = self.L + self.extra_delay + self.VL
        self.PL = int(pitch_lookahead)
        assert self.L % self.C == 0, 'chunk must divide encoder lookahead'
        assert (self.VL + self.extra_delay) % self.C == 0, 'aligned vocoder lookahead must divide chunk'
        assert 0 <= self.PL <= self.L
        assert enc.lookahead.left == 0
        self.ref, self.scale = float(logf0_ref), float(logf0_scale)
        self.state_names, self._init = [], []
        self._build_states()

    # ---------------- state layout ----------------
    def _add(self, name, value):
        self.state_names.append(name); self._init.append(value)

    def _build_states(self):
        D = self.enc.lookahead.conv.in_channels
        L, past = self.L, self.W - 1
        f = lambda *s, v=0.0: torch.full(s, float(v))
        # control features
        self._add('yin_tail', f(1, 1024 - HOP))
        for n, v in (('rms_peak', 1e-3), ('last_lf', math.log(F0_PRIOR_HZ)), ('en_peak', EN_INIT_DB),
                     ('mean', math.log(F0_PRIOR_HZ)), ('m2', F0_PRIOR_SD ** 2), ('sm', STAT_N0_MEAN), ('sv', STAT_N0_VAR)):
            self._add(n, f(1, v=v))
        self._add('h_lf', f(1, 4, v=math.log(F0_PRIOR_HZ))); self._add('h_v', f(1, 2))
        # delay line for controls (lf_t, vuv, en)
        if L > self.PL:
            self._add('ctl_delay', f(1, 3, L - self.PL))   # controls of content frame k come from analysis frame k + PL
        # encoder front
        for i, (m, ch) in enumerate(zip((self.enc.enc1, self.enc.enc2, self.enc.enc3, self.enc.enc4), (1, 64, 128, 256))):
            self._add(f'enc{i + 1}', f(1, ch, m.pad))
        self._add('look', f(1, D, L))
        self._add('calls', f(1))                       # number of steps done (saturates)
        # --- everything below belongs to the "back" (delayed) part and is held at init while priming ---
        self.back_start = len(self.state_names)
        for i, blk in enumerate(self.enc.attn_layers):
            H = blk.attn.num_heads
            self._add(f'k{i}', f(1, H, past, D // H)); self._add(f'v{i}', f(1, H, past, D // H))
            if blk.conv_mod is not None:
                self._add(f'cm{i}', f(1, D, blk.conv_mod.pad))
        self._add('att_len', f(1))
        n0 = self.ad.norm.n0
        pm, pv = self.ad.norm.prior_mean.detach().cpu(), self.ad.norm.prior_var.detach().cpu()
        self._add('norm_s1', (n0 * pm)[None, :].clone())
        self._add('norm_s2', (n0 * (pv + pm ** 2))[None, :].clone())
        self._add('norm_n', f(1, v=n0))
        if self.extra_delay:
            self._add('extra_a', f(1, D, self.extra_delay))
            self._add('extra_feat', f(1, 3, self.extra_delay))
            self._add('extra_ctl', f(1, 3, self.extra_delay))
        self._add('f0_in', f(1, 3, self.dec.f0_in.pad))
        self._add('h_hist', f(1, D, self.dec.pre.conv.kernel_size[0] - 1 + self.VL))
        if self.VL:
            self._add('voc_delay', f(1, 3, self.VL))   # filled from the first content frame (so it comes before out_start)
        self.out_start = len(self.state_names)         # states from here on are held until the vocoder lookahead is filled too
        self._add('exc_prev', f(1, 3)); self._add('exc_started', f(1))
        self._add('phase', f(1, self.dec.src.n_harm))
        for i, (up, mrf) in enumerate(zip(self.dec.ups, self.dec.mrf)):
            cin, cout = up.in_channels, up.out_channels
            self._add(f'up{i}', f(1, cin, 1))
            for j, blk in enumerate(mrf):
                for n, (a, b) in enumerate(zip(blk.c1, blk.c2)):
                    self._add(f'm{i}_{j}_{n}a', f(1, cout, a.pad)); self._add(f'm{i}_{j}_{n}b', f(1, cout, b.pad))
        self._add('post', f(1, self.dec.post.conv.in_channels, self.dec.post.pad))
        self._add('gate_prev', f(1))                   # previous frame's output-gate gain

    def init_states(self):
        return [t.clone() for t in self._init]

    # ---------------- parts ----------------
    def _features(self, audio, S):
        x = torch.cat([S['yin_tail'], audio], 1)
        fr = torch.cat([x[:, i * HOP:i * HOP + 1024] for i in range(self.C)], 0)
        tau, has, rms = yin_core(fr)
        S['yin_tail'] = x[:, -(1024 - HOP):]
        db = 20 * torch.log10(audio.reshape(self.C, HOP).pow(2).mean(-1).sqrt() + 1e-5)
        out = []
        for f in range(self.C):
            r1, h1 = rms[f:f + 1], has[f:f + 1]
            S['rms_peak'] = torch.maximum(r1, S['rms_peak'] * RMS_PEAK_DECAY)
            v = (h1 & (r1 > 0.02 * S['rms_peak'])).float()
            lf_raw = torch.where(v > 0, torch.log((SAMPLE_RATE / tau[f:f + 1]).clamp_min(1.0)), S['last_lf'])
            S['last_lf'] = lf_raw
            h = torch.cat([S['h_lf'], lf_raw[:, None]], 1)
            lf = h.sort(1).values[:, 2]                                   # median of 5
            S['h_lf'] = h[:, 1:]
            hv = torch.cat([S['h_v'], v[:, None]], 1)
            vv = (hv.mean(1) > 0.5).float()
            S['h_v'] = hv[:, 1:]
            S['en_peak'] = torch.maximum(db[f:f + 1], S['en_peak'] - EN_DECAY_DB)
            en = (db[f:f + 1] - S['en_peak']).clamp(-80, 0)
            vm = vv > 0
            sm = torch.where(vm, S['sm'] * STAT_DECAY + 1.0, S['sm'])
            mean_new = torch.where(vm, S['mean'] + (lf - S['mean']) / sm, S['mean'])
            sv = torch.where(vm, S['sv'] * STAT_DECAY + 1.0, S['sv'])
            m2 = torch.where(vm, S['m2'] + ((lf - S['mean']) * (lf - mean_new) - S['m2']) / sv, S['m2'])
            S['sm'], S['sv'], S['mean'], S['m2'] = sm, sv, mean_new, m2
            out.append(torch.stack([lf, vv, en, mean_new, m2.sqrt().clamp(0.03, 0.5)], 1))
        return torch.stack(out, 2)                                        # [1, 5, C]

    def _attention(self, blk, xt, kc, vc, mask):
        att = blk.attn
        D, H = att.embed_dim, att.num_heads
        q, k, v = F.linear(xt, att.in_proj_weight, att.in_proj_bias).chunk(3, -1)
        split = lambda t: t.reshape(1, t.shape[1], H, D // H).transpose(1, 2)
        q, k, v = split(q), torch.cat([kc, split(k)], 2), torch.cat([vc, split(v)], 2)
        score = q @ k.transpose(-1, -2) / math.sqrt(D // H) + mask
        o = (score.softmax(-1) @ v).transpose(1, 2).reshape(1, xt.shape[1], D)
        keep = self.W - 1
        return att.out_proj(o), k[:, :, -keep:], v[:, :, -keep:]

    def _encoder_back(self, x, S):                                        # x [1, D, C] lookahead-conv output
        C, past = self.C, self.W - 1
        xt = x.transpose(1, 2)
        pos = torch.arange(past + C)
        q = torch.arange(C)[:, None] + past                               # absolute position of each query in [cache | new]
        ok = (pos[None] <= q) & (pos[None] >= q - past) & (pos[None] >= past - S['att_len'].long())
        mask = torch.where(ok, torch.zeros(1), torch.full((1,), -1e9))[None, None]
        for i, blk in enumerate(self.enc.attn_layers):
            a, S[f'k{i}'], S[f'v{i}'] = self._attention(blk, xt, S[f'k{i}'], S[f'v{i}'], mask)
            xt = blk.norm_attn(xt + a)
            xt = blk.norm_ff(xt + blk.ff(xt))
            cm = blk.conv_mod
            if cm is not None:
                y = F.glu(cm.pw1(cm.norm(xt)), dim=-1).transpose(1, 2)
                z = torch.cat([S[f'cm{i}'], y], 2)
                S[f'cm{i}'] = z[:, :, -cm.pad:]
                xt = xt + cm.pw2(cm.act(cm.dw(z).transpose(1, 2)))
        S['att_len'] = (S['att_len'] + C).clamp(max=past)
        return xt.transpose(1, 2)

    def _norm(self, x, S):                                                # recursive form of CausalEMANorm
        a, eps = self.ad.norm.decay, self.ad.norm.eps
        s1, s2, n, out = S['norm_s1'], S['norm_s2'], S['norm_n'], []
        for t in range(self.C):
            xt = x[:, :, t]
            s1, s2, n = a * s1 + xt, a * s2 + xt * xt, a * n + 1.0
            mean = s1 / n
            var = (s2 / n - mean ** 2).clamp_min(eps)
            out.append((xt - mean) / torch.sqrt(var + eps))
        S['norm_s1'], S['norm_s2'], S['norm_n'] = s1, s2, n
        return torch.stack(out, 2)

    def _excitation(self, hz, vuv, gate, noise, S):
        src = self.dec.src
        cur = torch.stack([hz, vuv, gate], 1)                             # [1, 3, C]
        first = torch.where(S['exc_started'] > 0, S['exc_prev'], cur[:, :, 0])
        prev = torch.cat([first[:, :, None], cur[:, :, :-1]], 2)
        ramp = (torch.arange(HOP, dtype=torch.float32) + 1) / HOP
        up = (prev[..., None] * (1 - ramp) + cur[..., None] * ramp).reshape(1, 3, -1)
        S['exc_prev'] = cur[:, :, -1]; S['exc_started'] = torch.ones(1)
        f0, v, gt = up[:, 0], up[:, 1], up[:, 2]
        k = torch.arange(1, src.n_harm + 1, dtype=torch.float32)
        inc = f0[:, None, :] * k[None, :, None] / src.sr
        cyc = S['phase'][:, :, None] + torch.cumsum(inc, -1)
        S['phase'] = cyc[:, :, -1] - torch.floor(cyc[:, :, -1])
        sines = torch.sin(2 * math.pi * cyc) * (inc < 0.5).float() * torch.rsqrt(k).view(1, -1, 1) * 4.0
        nz = noise * (0.01 * v + 0.033 * (1.0 - v)) * gt
        s = torch.cat([0.1 * sines * v[:, None], nz[:, None]], 1)
        return torch.tanh(src.merge(s.transpose(1, 2)).transpose(1, 2))

    def _cconv(self, name, conv, x, S):
        z = torch.cat([S[name], x], 2)
        S[name] = z[:, :, z.shape[2] - S[name].shape[2]:]
        return conv(z)

    def _vocoder_front(self, a, feat, S, first_ready):
        """h = adapter output + pitch features; `pre` over past frames plus the zero-init `pre_ahead` over VL future frames."""
        d = self.dec
        h = a + self._cconv('f0_in', d.f0_in.conv, feat, S)
        if self.extra_delay:
            # The initial delay zeros must be zero activations, not the biased conv's output for zero features.
            initial_padding = first_ready[:, None, None] & (
                torch.arange(self.C)[None, None, :] < self.extra_delay
            )
            h = torch.where(initial_padding, torch.zeros_like(h), h)
        z = torch.cat([S['h_hist'], h], 2)
        S['h_hist'] = z[:, :, self.C:]
        past = d.pre.conv.kernel_size[0] - 1
        x = d.pre.conv(z[:, :, :past + self.C])
        if self.VL:
            x = x + d.pre_ahead.conv(z[:, :, past:])[:, :, :self.C]
        return x

    def _decoder(self, x, spk, e, S):
        d = self.dec
        for i, (r, up, exc, mrf, film) in enumerate(zip(d.rates, d.ups, d.exc, d.mrf, d.film)):
            L = x.shape[-1]
            h = F.leaky_relu(x, 0.1)
            z = torch.cat([S[f'up{i}'], h], 2)
            S[f'up{i}'] = h[:, :, -1:]
            x = up(z)[..., r:r + L * r] + exc(e)
            outs = []
            for j, blk in enumerate(mrf):
                y = x
                for n, (c1, c2) in enumerate(zip(blk.c1, blk.c2)):
                    t = F.leaky_relu(self._cconv(f'm{i}_{j}_{n}a', c1.conv, F.leaky_relu(y, 0.1), S), 0.1)
                    y = y + self._cconv(f'm{i}_{j}_{n}b', c2.conv, t, S)
                outs.append(y)
            x = torch.stack(outs, 0).mean(0)
            g, b = film(spk).chunk(2, dim=-1)
            x = x * (1.0 + g.unsqueeze(-1)) + b.unsqueeze(-1)
        return torch.tanh(self._cconv('post', d.post.conv, F.leaky_relu(x, 0.1), S))[:, 0]

    # ---------------- one step ----------------
    def forward(self, audio, noise, spk, mu_t, sd_t, use_gate, *states):
        S = dict(zip(self.state_names, states))
        C, L = self.C, self.L
        feats = self._features(audio, S)
        lf, vuv, en, mu, sd = feats.unbind(1)
        lf_t = mu_t[:, None] + sd_t[:, None] * (lf - mu) / sd
        ctl = torch.stack([lf_t, vuv, en], 1)
        if self.L > self.PL:
            z = torch.cat([S['ctl_delay'], ctl], 2)
            ctl, S['ctl_delay'] = z[:, :, :C], z[:, :, C:]
        lf_t, vuv, en = ctl.unbind(1)

        x = audio[:, None]
        for i, m in enumerate((self.enc.enc1, self.enc.enc2, self.enc.enc3, self.enc.enc4)):
            z = torch.cat([S[f'enc{i + 1}'], x], 2)
            S[f'enc{i + 1}'] = z[:, :, -m.pad:]
            x = m.act(m.conv(z))
        z = torch.cat([S['look'], x], 2)                                  # [1, D, L + C]
        S['look'] = z[:, :, C:]
        x = self.enc.lookahead.act(self.enc.lookahead.conv(z))[:, :, :C]  # frames delayed by L

        call_index = S['calls']
        ready = call_index >= L // C                                      # False while the encoder lookahead is still filling
        first_ready = call_index == L // C
        out_ready = S['calls'] >= self.delay_frames // C                  # False while encoder/vocoder alignment is still filling
        S['calls'] = (S['calls'] + 1).clamp(max=1000)

        x = self._encoder_back(x, S)
        g, b = self.ad.net(spk).chunk(2, dim=-1)
        a = (1.0 + g).unsqueeze(-1) * self._norm(x, S) + b.unsqueeze(-1)
        feat = torch.stack([(lf_t - self.ref) / self.scale, vuv, en / 20.0], 1)
        if self.extra_delay:
            z = torch.cat([S['extra_a'], a], 2)
            a, S['extra_a'] = z[:, :, :C], z[:, :, C:]
            z = torch.cat([S['extra_feat'], feat], 2)
            feat, S['extra_feat'] = z[:, :, :C], z[:, :, C:]
            z = torch.cat([S['extra_ctl'], torch.stack([lf_t, vuv, en], 1)], 2)
            ctl, S['extra_ctl'] = z[:, :, :C], z[:, :, C:]
            lf_t, vuv, en = ctl.unbind(1)
        x = self._vocoder_front(a, feat, S, first_ready)                  # frames delayed by a further VL
        if self.VL:
            z = torch.cat([S['voc_delay'], torch.stack([lf_t, vuv, en], 1)], 2)
            S['voc_delay'] = z[:, :, C:]
            lf_t, vuv, en = z[:, :, :C].unbind(1)
        gate = ((en + 50.0) / 30.0).clamp(0, 1)
        hz = torch.exp(lf_t).clamp(F0_MIN * 0.5, F0_MAX * 2) * (vuv > 0).float()
        e = self._excitation(hz, vuv, gate, noise, S)
        y = self._decoder(x, spk, e, S)

        # causal output gate (gate_prev keeps the previous frame value)
        gain = ((en + 60.0) / 20.0).clamp(0, 1)
        prev = torch.cat([torch.where(S['calls'] > self.delay_frames // C + 1, S['gate_prev'], gain[:, 0])[:, None], gain[:, :-1]], 1)
        ramp = (torch.arange(HOP, dtype=torch.float32) + 1) / HOP
        gup = (prev[:, :, None] * (1 - ramp) + gain[:, :, None] * ramp).reshape(1, -1)
        S['gate_prev'] = gain[:, -1]
        y = y * torch.where(use_gate > 0, gup, torch.ones_like(gup))
        y = torch.where(out_ready, y, torch.zeros_like(y))

        # hold downstream states at their initial values until their first real frame arrives
        for j in range(self.back_start, len(self.state_names)):
            name, init = self.state_names[j], self._init[j]
            S[name] = torch.where(out_ready if j >= self.out_start else ready, S[name], init)
        return (y,) + tuple(S[n] for n in self.state_names)
