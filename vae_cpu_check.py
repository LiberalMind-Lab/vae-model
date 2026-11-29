import os, sys, numpy as np, torch, av
sys.path.insert(0, os.path.expanduser("~"))
os.environ.pop("PJRT_DEVICE", None)
from vae import VAE
torch.set_num_threads(64)
R = os.path.expanduser("~")
T = 33
src, t0 = f"{R}/ego256/EA1-0024.mp4", 1439.0
frames = []
with av.open(src) as c:
    s = c.streams.video[0]
    c.seek(int(t0 / s.time_base), stream=s)
    for f in c.decode(s):
        if float(f.pts * s.time_base) < t0: continue
        frames.append(f.to_ndarray(format="rgb24"))
        if len(frames) == T: break
x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
vae = VAE(); vae.load_state_dict(torch.load(f"{R}/vae_run/last.pt", map_location="cpu")["model"]); vae.eval()
with torch.no_grad():
    mu, lv = vae.enc(x)
    rec = vae.dec(mu).clamp(-1, 1)
print("mu std %.2f | logvar mean %.2f | L1 %.4f" % (mu.std(), lv.mean(), (rec - x).abs().mean()))
both = torch.cat([x, rec], 4)[0].permute(1, 2, 3, 0)
both = ((both + 1) * 127.5).byte().numpy()
out = f"{R}/wm1b_run/vae_recon_compare.mp4"
with av.open(out, "w") as c:
    st = c.add_stream("libx264", rate=24); st.width, st.height = 512, 256; st.pix_fmt = "yuv420p"
    for fr in both:
        for p in st.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")): c.mux(p)
    for p in st.encode(): c.mux(p)
print("saved", out)
