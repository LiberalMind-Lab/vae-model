import torch, torch.nn as nn, torch.nn.functional as F

class PixelNorm(nn.Module):
    def forward(s, x):
        return x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6)

class Conv3d(nn.Module):
    def __init__(s, cin, cout, k=3, causal=True):
        super().__init__()
        s.k, s.causal = k, causal
        s.conv = nn.Conv3d(cin, cout, k, padding=(0, k // 2, k // 2))
    def forward(s, x):
        if s.k > 1:
            p = s.k - 1
            if s.causal:
                x = torch.cat([x[:, :, :1].expand(-1, -1, p, -1, -1), x], 2)
            else:
                x = torch.cat([x[:, :, :1].expand(-1, -1, p // 2, -1, -1), x,
                               x[:, :, -1:].expand(-1, -1, p // 2, -1, -1)], 2)
        return s.conv(x)

class ResBlock(nn.Module):
    def __init__(s, c, causal):
        super().__init__()
        s.n1, s.c1 = PixelNorm(), Conv3d(c, c, causal=causal)
        s.n2, s.c2 = PixelNorm(), Conv3d(c, c, causal=causal)
    def forward(s, x):
        h = s.c1(F.silu(s.n1(x)))
        return x + s.c2(F.silu(s.n2(h)))

FACT = {"spatial": (1, 2), "temporal": (2, 1), "spatiotemporal": (2, 2)}

class Down(nn.Module):
    def __init__(s, cin, cout, kind):
        super().__init__()
        s.ft, s.fs = FACT[kind]
        f = s.ft * s.fs * s.fs
        s.cout, s.group = cout, cin * f // cout
        s.conv = Conv3d(cin, cout // f, causal=True)
    def s2d(s, x):
        if s.ft == 2:
            x = torch.cat([x[:, :, :1], x], 2)
        B, C, T, H, W = x.shape
        ft, fs = s.ft, s.fs
        x = x.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs).permute(0, 1, 3, 5, 7, 2, 4, 6)
        return x.reshape(B, C * ft * fs * fs, T // ft, H // fs, W // fs)
    def forward(s, x):
        res = s.s2d(x)
        B, _, T, H, W = res.shape
        res = res.view(B, s.cout, s.group, T, H, W).mean(2)
        return s.s2d(s.conv(x)) + res

class Up(nn.Module):
    def __init__(s, cin, cout, kind, k=3):
        super().__init__()
        s.ft, s.fs = FACT[kind]
        f = s.ft * s.fs * s.fs
        s.cout, s.rep = cout, cout * f // cin
        s.conv = Conv3d(cin, cout * f, k=k, causal=False)
    def d2s(s, x):
        B, _, T, H, W = x.shape
        ft, fs, c = s.ft, s.fs, s.cout
        x = x.view(B, c, ft, fs, fs, T, H, W).permute(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(B, c, T * ft, H * fs, W * fs)
        return x[:, :, 1:] if ft == 2 else x
    def forward(s, x):
        return s.d2s(s.conv(x)) + s.d2s(x.repeat_interleave(s.rep, 1))

P = 4
def patchify(x):
    B, C, T, H, W = x.shape
    x = x.view(B, C, T, H // P, P, W // P, P).permute(0, 1, 4, 6, 2, 3, 5)
    return x.reshape(B, C * P * P, T, H // P, W // P)
def unpatchify(x):
    B, C, T, H, W = x.shape
    x = x.view(B, C // (P * P), P, P, T, H, W).permute(0, 1, 4, 5, 2, 6, 3)
    return x.reshape(B, C // (P * P), T, H * P, W * P)

class Encoder(nn.Module):
    def __init__(s, ch=(128, 256, 512, 512), layers=(4, 6, 4, 2, 2), z=128):
        super().__init__()
        kinds = ("spatial", "temporal", "spatiotemporal", "spatiotemporal")
        nxt = list(ch[1:]) + [ch[-1]]
        L = [Conv3d(3 * P * P, ch[0])]
        for i in range(4):
            L += [ResBlock(ch[i], True) for _ in range(layers[i])]
            L.append(Down(ch[i], nxt[i], kinds[i]))
        L += [ResBlock(nxt[-1], True) for _ in range(layers[4])]
        L += [PixelNorm(), nn.SiLU(), Conv3d(nxt[-1], z + 1)]
        s.net, s.z = nn.Sequential(*L), z
    def forward(s, x):
        h = s.net(patchify(x))
        return h[:, :s.z], h[:, s.z:].expand(-1, s.z, -1, -1, -1)

class Decoder(nn.Module):
    def __init__(s, z=128):
        super().__init__()
        R = lambda c, n: [ResBlock(c, False) for _ in range(n)]
        L = [Conv3d(z, 1024, causal=False)]
        L += R(1024, 2)
        L.append(Up(1024, 512, "spatiotemporal", k=1))
        L += R(512, 4)
        L.append(Up(512, 512, "spatiotemporal"))
        L += R(512, 6)
        L.append(Up(512, 256, "temporal"))
        L += R(256, 4)
        L.append(Up(256, 128, "spatial"))
        L += [PixelNorm(), nn.SiLU(), Conv3d(128, 3 * P * P, causal=False)]
        s.net = nn.Sequential(*L)
    def forward(s, z):
        return unpatchify(s.net(z))

class VAE(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc, s.dec = Encoder(), Decoder()
    def forward(s, x):
        mu, logvar = s.enc(x)
        logvar = logvar.clamp(-30, 20)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return s.dec(z), mu, logvar
