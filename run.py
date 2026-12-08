#!/usr/bin/env python3
"""SPARC rotation curves: Newton vs MOND vs Quantized Inertia vs NFW.
Usage: python run.py [H0_km_s_Mpc]   (default 70)"""
import io, json, re, sys, zipfile, webbrowser, urllib.request
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

URL = "http://astroweb.cwru.edu/SPARC/Rotmod_LTG.zip"
ROOT = Path(__file__).parent
ZIP = ROOT / "data" / "Rotmod_LTG.zip"
H0 = float(sys.argv[1]) if len(sys.argv) > 1 else 70.0
G = 4.30091e-6                       # kpc (km/s)^2 / Msun
U = 1e6 / 3.0857e19                  # (km/s)^2/kpc -> m/s^2
A0 = 1.2e-10 / U                     # MOND a0 (fixed)
L_SI = 2.998e8 * H0 * 1e3 / 3.0857e22  # QI scale  L = 2c^2/Theta = c*H0  (m/s^2)
LQI = L_SI / U
MODELS = ["newton", "mond", "qi", "nfw"]


def fetch():
    if not ZIP.exists():
        ZIP.parent.mkdir(exist_ok=True)
        print("Downloading SPARC rotmod files...")
        urllib.request.urlretrieve(URL, ZIP)
    out = []
    with zipfile.ZipFile(ZIP) as z:
        for n in sorted(z.namelist()):
            if not n.endswith("_rotmod.dat"):
                continue
            txt = z.read(n).decode()
            D = float(re.search(r"Distance\s*=\s*([\d.]+)", txt).group(1))
            a = np.atleast_2d(np.loadtxt(io.StringIO(txt)))
            out.append(dict(name=Path(n).name.replace("_rotmod.dat", ""), D=D, r=a[:, 0], v=a[:, 1],
                            e=np.maximum(a[:, 2], 2.0), vg=a[:, 3], vd=a[:, 4], vb=a[:, 5]))
    return out


def vb2(g, yd):  # baryonic V^2, bulge M/L = 1.4 * disk M/L
    s = g["vg"] * abs(g["vg"]) + yd * g["vd"] * abs(g["vd"]) + 1.4 * yd * g["vb"] * abs(g["vb"])
    return np.maximum(s, 1e-6)


def mond_a(gn):
    return gn * (0.5 + np.sqrt(0.25 + A0 / gn))


def qi_a(gn):
    """Solve gN = a (1 - exp(-a/L)): m_i = m(1 - exp(-a/L)); a -> sqrt(gN L) at low a."""
    lo, hi = gn.copy(), gn + 3 * np.sqrt(gn * LQI) + 1e-3 * LQI
    for _ in range(60):
        m = (lo + hi) / 2
        f = m * (1 - np.exp(-m / LQI)) - gn
        hi, lo = np.where(f > 0, m, hi), np.where(f > 0, lo, m)
    return (lo + hi) / 2


def vmodel(m, g, p):
    b, r = vb2(g, p[0]), g["r"]
    if m == "newton": return np.sqrt(b)
    if m == "mond": return np.sqrt(mond_a(b / r) * r)
    if m == "qi": return np.sqrt(qi_a(b / r) * r)
    rs = 10 ** p[1]; x = r / rs
    return np.sqrt(b + 4 * np.pi * G * 10 ** p[2] * rs ** 3 / r * (np.log1p(x) - x / (1 + x)))


def fit(m, g):
    # residuals + lognormal prior on stellar M/L (0.5 +- 0.1 dex)
    res = lambda p: np.append((g["v"] - vmodel(m, g, p)) / g["e"], np.log10(p[0] / 0.5) / 0.1)
    if m == "nfw":
        starts, lb, ub = [[.5, .5, 7], [.5, 1, 6.5], [.5, 1.5, 6], [.5, 2, 5.5]], [.1, -.5, 4], [1.2, 2.7, 10]
    else:
        starts, lb, ub = [[.5]], [.1], [1.2]
    best = min((least_squares(res, s, bounds=(lb, ub)) for s in starts), key=lambda s: s.cost)
    v = vmodel(m, g, best.x)
    chi = float((((g["v"] - v) / g["e"]) ** 2).sum()); k = len(best.x)
    return dict(p=best.x, v=v, chi=chi, k=k, bic=chi + k * np.log(len(g["r"])))


def main():
    gals = fetch()
    print(f"{len(gals)} galaxies | H0={H0} | QI L=c*H0={L_SI:.2e} m/s^2")
    out, pts = [], []
    wins, tot = dict.fromkeys(MODELS, 0), dict.fromkeys(MODELS, 0.0)
    for gi, g in enumerate(gals):
        fits = {m: fit(m, g) for m in MODELS}
        win = min(fits, key=lambda m: fits[m]["bic"]); wins[win] += 1
        for m in MODELS: tot[m] += fits[m]["bic"]
        gb, go = vb2(g, .5) / g["r"] * U, g["v"] ** 2 / g["r"] * U
        ok = (g["v"] > 0) & (go > 0)
        pts += [[round(float(a), 3), round(float(b), 3), gi] for a, b in zip(np.log10(gb[ok]), np.log10(go[ok]))]
        mm = {}
        for m, f in fits.items():
            mm[m] = dict(v=np.round(f["v"], 1).tolist(), chi=round(f["chi"], 2), bic=round(f["bic"], 2),
                         k=f["k"], yd=round(float(f["p"][0]), 3))
        out.append(dict(n=g["name"], D=g["D"], win=win, m=mm, **{k: np.round(g[k], 2).tolist() for k in
                   ("r", "v", "e", "vg", "vd", "vb")}))
        print(f"[{gi + 1:3d}/{len(gals)}] {g['name']:<10} winner: {win}")
    x = np.linspace(-13, -8, 50); gn = 10 ** x / U
    data = dict(meta=dict(h0=H0, L=L_SI, a0=1.2e-10), gal=out, wins=wins, tot=tot,
                rar=dict(pts=pts, x=x.tolist(), mond=np.log10(mond_a(gn) * U).round(3).tolist(),
                         qi=np.log10(qi_a(gn) * U).round(3).tolist()))
    (ROOT / "results.json").write_text(json.dumps(data))
    html = (ROOT / "dashboard_template.html").read_text().replace("__DATA__", json.dumps(data))
    (ROOT / "dashboard.html").write_text(html)
    print("Total BIC:", {k: round(v) for k, v in tot.items()}, "\nWins:", wins)
    webbrowser.open((ROOT / "dashboard.html").resolve().as_uri())


if __name__ == "__main__":
    main()
