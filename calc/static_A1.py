"""Static analysis of input shaft A1 - FMD homework project 2026/27, group data P=65 kW, n=1150 rpm."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
FIG = Path(__file__).resolve().parent.parent / "figures"

# ---------------- input data
P, n = 65e3, 1150.0
mn, z1, psi, phin = 8.0, 11, np.radians(15), np.radians(20)
sy = 930.0
# ---------------- geometry (mm), z from left end of shaft
L = 362.0
zR1 = 24.0                      # mid face width of R1 (hub 6..42)
zA = 74.0                       # mid-width of NJ 2212 (B=28) against shoulder at 88
zB1, zB2 = 239.0, 264.0         # mid-widths of 6212 and NU 1012 (from Fig. 3)
zB = 0.5 * (zB1 + zB2)
zT = L                          # input torque applied at the shaft end (Fig. 4)
S = {"S2": 34.0, "S4": 57.0, "S5": 88.0}

def d_nom(z):
    if z < 4: return 40.0
    if z < 6: return 38.0           # circlip groove
    if z < 42: return 40.0          # pinion seat (keyed)
    if z < 57: return 45.0
    if z < 88: return 60.0          # bearing A seat
    if z < 228: return 74.0
    if z < 277: return 60.0         # bearing unit B seat
    if z < 279: return 56.0         # circlip groove
    if z < 298: return 60.0
    return 56.0
def d_static(z):                    # keyseat 10x8, t1 = 5 mm, z = 7..37
    return d_nom(z) - 5.0 if 7 <= z <= 37 else d_nom(z)

# ---------------- gear forces
T = P / (2 * np.pi * n / 60)                    # N m
mt = mn / np.cos(psi); d1 = z1 * mt; r1 = d1 / 2
phit = np.arctan(np.tan(phin) / np.cos(psi))
Ft = T * 1e3 / r1; Fr = Ft * np.tan(phit); Fa = Ft * np.tan(psi)

# ---------------- reactions  (Fr:+x, Ft:+y, Fa:-z at x=-r1)
# x: Fr + RxA + RxB = 0 ;  My about origin: zR1*Fr - r1*Fa + zA*RxA + zB*RxB = 0
RxB = -(zR1 * Fr - r1 * Fa - zA * Fr) / (zB - zA)
RxA = -Fr - RxB
# y: Ft + RyA + RyB = 0 ;  zR1*Ft + zA*RyA + zB*RyB = 0
RyB = -(zR1 * Ft - zA * Ft) / (zB - zA)
RyA = -Ft - RyB
RzB = Fa

# ---------------- internal loads (positive face, = minus resultant of left-side loads)
zz = np.linspace(0, L, 3621)
def H(a): return (zz > a).astype(float)
N  = Fa * H(zR1) - RzB * H(zB)
My = ((zz - zR1) * Fr * H(zR1) + r1 * Fa * H(zR1) + (zz - zA) * RxA * H(zA) + (zz - zB) * RxB * H(zB)) * 1e-3
Mx = -((zz - zR1) * Ft * H(zR1) + (zz - zA) * RyA * H(zA) + (zz - zB) * RyB * H(zB)) * 1e-3
Mb = np.hypot(Mx, My)
Mt = T * (H(zR1) - H(zT - 1e-9))

ds = np.array([d_static(z) for z in zz]); dn = np.array([d_nom(z) for z in zz])
A = np.pi * ds**2 / 4; Wb = np.pi * ds**3 / 32; Wt = np.pi * ds**3 / 16
sN = N / A; sM = Mb * 1e3 / Wb; tau = Mt * 1e3 / Wt
stot = sN + sM; sid = np.sqrt(stot**2 + 3 * tau**2)
SF = np.where(sid > 1e-6, sy / np.maximum(sid, 1e-9), np.inf)

def at(z, arr):
    return np.interp(z, zz, arr)

out = {}
print(f"T={T:.2f} Nm  mt={mt:.4f} d1={d1:.3f} r1={r1:.3f} phit={np.degrees(phit):.3f}")
print(f"Ft={Ft:.1f} Fr={Fr:.1f} Fa={Fa:.1f}")
print(f"zR1={zR1} zA={zA} zB={zB} L={L}")
print(f"RxA={RxA:.1f} RxB={RxB:.1f} RyA={RyA:.1f} RyB={RyB:.1f} RzB={RzB:.1f}")
for k, z in S.items():
    zq = z - 1e-6   # small-diameter (left) side of the shoulder
    d = d_static(zq); nN, mx, my, mb, mt_ = (at(zq, a) for a in (N, Mx, My, Mb, Mt))
    a_ = np.pi*d**2/4; wb = np.pi*d**3/32; wt = 2*wb
    sn, sm, ta = nN/a_, mb*1e3/wb, mt_*1e3/wt; st = sn+sm; si = np.hypot(st, np.sqrt(3)*ta)
    print(f"{k} z={z} d_st={d} N={nN:.1f} Mx={mx:.2f} My={my:.2f} Mb={mb:.2f} Mt={mt_:.2f} sN={sn:.2f} sM={sm:.2f} tau={ta:.2f} stot={st:.2f} sid={si:.2f} SF={sy/si:.2f}")
i = np.argmax(Mb); print(f"Mb_max={Mb[i]:.2f} at z={zz[i]:.1f};  Mt_max={Mt.max():.2f}")
j = np.argmax(sid); print(f"crit z={zz[j]:.1f} sN={sN[j]:.2f} sM={sM[j]:.2f} tau={tau[j]:.2f} Mb={Mb[j]:.1f}"); print(f"sid_max={sid[j]:.2f} at z={zz[j]:.1f} d={ds[j]}  SFmin={sy/sid[j]:.2f}")

# ---------------- plots
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.figsize": (6.3, 2.6)})
def mark(ax):
    for k, z in S.items():
        ax.axvline(z, color="tab:red", lw=.7, ls="--"); ax.text(z, ax.get_ylim()[1], k, color="tab:red", ha="center", va="bottom", fontsize=7)
def single(name, y, lab, col="tab:blue"):
    fig, ax = plt.subplots(); ax.plot(zz, y, color=col); ax.fill_between(zz, y, alpha=.15, color=col)
    ax.set_xlabel("z [mm]"); ax.set_ylabel(lab); ax.set_xlim(0, L); mark(ax); fig.tight_layout(); fig.savefig(FIG / name); plt.close(fig)
single("N_z.pdf", N, "N [N]")
single("My_z.pdf", My, "$M_y$ [Nm]")
single("Mx_z.pdf", Mx, "$M_x$ [Nm]")
single("Mb_z.pdf", Mb, "$M_{b,tot}$ [Nm]")
single("Mt_z.pdf", Mt, "$M_t$ [Nm]")

fig, axs = plt.subplots(3, 1, sharex=True, figsize=(6.3, 5))
for ax, y, lab in zip(axs, [A, Wb / 1e3, Wt / 1e3], ["A [mm$^2$]", "$W_b$ [$10^3$ mm$^3$]", "$W_t$ [$10^3$ mm$^3$]"]):
    ax.plot(zz, y); ax.set_ylabel(lab)
axs[-1].set_xlabel("z [mm]"); axs[0].set_xlim(0, L); [mark(a) for a in axs]; fig.tight_layout(); fig.savefig(FIG / "section_props.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.3, 3))
ax.plot(zz, sN, label=r"$\sigma_N$"); ax.plot(zz, sM, label=r"$\sigma_{M_B}$"); ax.plot(zz, tau, label=r"$\tau_{M_t}$")
ax.set_xlabel("z [mm]"); ax.set_ylabel("stress [MPa]"); ax.set_xlim(0, L); ax.legend(); mark(ax); fig.tight_layout(); fig.savefig(FIG / "stress_components.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.3, 3))
ax.plot(zz, stot, label=r"$\sigma_{tot}$"); ax.plot(zz, sid, label=r"$\sigma_{id}$ (von Mises)", color="k")
ax.set_xlabel("z [mm]"); ax.set_ylabel("stress [MPa]"); ax.set_xlim(0, L); ax.legend(); mark(ax); fig.tight_layout(); fig.savefig(FIG / "equivalent_stress.pdf"); plt.close(fig)
