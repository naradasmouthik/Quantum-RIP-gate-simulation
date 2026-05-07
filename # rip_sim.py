import numpy as np
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from qutip import *
from mpl_toolkits.mplot3d import Axes3D

# -----------------------------
# PARAMETERS
# -----------------------------
N = 8

wr = 6.0 * 2*np.pi
wq1 = 5.0 * 2*np.pi
wq2 = 5.2 * 2*np.pi

g1 = 0.10 * 2*np.pi
g2 = 0.10 * 2*np.pi

eps = 0.25 * 2*np.pi
wd = wr

kappa = 0.01
gamma1 = 0.001
gamma2 = 0.001

tmax = 200
steps = 300
tlist = np.linspace(0, tmax, steps)

# Plot every nth Bloch point
skip = 10

# -----------------------------
# OPERATORS
# -----------------------------
a = tensor(destroy(N), qeye(2), qeye(2))
adag = a.dag()

sz1 = tensor(qeye(N), sigmaz(), qeye(2))
sm1 = tensor(qeye(N), sigmam(), qeye(2))

sz2 = tensor(qeye(N), qeye(2), sigmaz())
sm2 = tensor(qeye(N), qeye(2), sigmam())

# -----------------------------
# HAMILTONIAN
# -----------------------------
H0 = wr * adag * a + 0.5 * wq1 * sz1 + 0.5 * wq2 * sz2
Hc = g1 * (adag * sm1 + a * sm1.dag()) + g2 * (adag * sm2 + a * sm2.dag())
Hd = eps * (a + adag)

def drive_coeff(t, args):
    return np.cos(wd * t)

H = [H0 + Hc, [Hd, drive_coeff]]

# -----------------------------
# INITIAL STATE
# -----------------------------
vac = basis(N, 0)
plus = (basis(2, 0) + basis(2, 1)).unit()
psi0 = tensor(vac, plus, plus)

# -----------------------------
# COLLAPSE OPERATORS
# -----------------------------
c_ops = [
    np.sqrt(kappa) * a,
    np.sqrt(gamma1) * sm1,
    np.sqrt(gamma2) * sm2
]

# -----------------------------
# OBSERVABLES
# -----------------------------
n_res = adag * a
pop_q1 = sm1.dag() * sm1
pop_q2 = sm2.dag() * sm2

observables = [n_res, pop_q1, pop_q2]

# -----------------------------
# SOLVE
# -----------------------------
result = mesolve(
    H,
    psi0,
    tlist,
    c_ops,
    e_ops=observables,
    options={"store_states": True, "store_final_state": True}
)

print("states available:", hasattr(result, "states"))
print("number of states:", len(result.states))

# -----------------------------
# EXPECTATION PLOT
# -----------------------------
fig1 = plt.figure()

plt.plot(tlist, np.real(result.expect[0]), label="Resonator photons")
plt.plot(tlist, np.real(result.expect[1]), label="Qubit 1 excitation")
plt.plot(tlist, np.real(result.expect[2]), label="Qubit 2 excitation")

plt.xlabel("Time")
plt.ylabel("Expectation value")
plt.title("RIP Gate Dynamics")
plt.legend()

# -----------------------------
# BLOCH VECTOR EXTRACTION
# -----------------------------
x1, y1, z1 = [], [], []
x2, y2, z2 = [], [], []

for state in result.states:
    rho_q = state.ptrace([1, 2])
    rho1 = rho_q.ptrace(0)
    rho2 = rho_q.ptrace(1)

    x1.append(np.real(expect(sigmax(), rho1)))
    y1.append(np.real(expect(sigmay(), rho1)))
    z1.append(np.real(expect(sigmaz(), rho1)))

    x2.append(np.real(expect(sigmax(), rho2)))
    y2.append(np.real(expect(sigmay(), rho2)))
    z2.append(np.real(expect(sigmaz(), rho2)))

# Downsample for faster plotting
x1p, y1p, z1p = x1[::skip], y1[::skip], z1[::skip]
x2p, y2p, z2p = x2[::skip], y2[::skip], z2[::skip]

print("Bloch points after downsampling:", len(x1p))

# -----------------------------
# BLOCH PLOT
# -----------------------------
fig2 = plt.figure(figsize=(12, 5))

ax1 = fig2.add_subplot(121, projection='3d')
ax1.plot(x1p, y1p, z1p, linewidth=2)
ax1.set_title("Qubit 1 Bloch Trajectory")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")
ax1.set_xlim([-1, 1])
ax1.set_ylim([-1, 1])
ax1.set_zlim([-1, 1])

ax2 = fig2.add_subplot(122, projection='3d')
ax2.plot(x2p, y2p, z2p, linewidth=2)
ax2.set_title("Qubit 2 Bloch Trajectory")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Z")
ax2.set_xlim([-1, 1])
ax2.set_ylim([-1, 1])
ax2.set_zlim([-1, 1])

plt.tight_layout()
plt.show()