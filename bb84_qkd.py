"""
BB84 Quantum Key Distribution with Eavesdropper Detection
K N Reshma - Quantum Computing Virtual Internship project (Intermediate, Handbook Project 14 + extensions)

Run:   pip install qiskit qiskit-aer matplotlib
       python bb84_qkd.py
Prints results for Experiments A-D and saves two charts (qber_vs_eve_rate.png, noise_vs_attack.png).
AI assistance acknowledged: an AI assistant (Claude) helped plan and draft this code; reviewed by the author.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

SIM = AerSimulator()

# ---------- 1. Alice: random bits + random bases ----------
def alice_prepare(n, rng):
    bits  = rng.integers(0, 2, n)   # secret raw bits
    bases = rng.integers(0, 2, n)   # 0 = Z basis (+), 1 = X basis (x)
    return bits, bases

def encode(bit, basis):
    """Encode one bit: Z basis -> |0>/|1>, X basis -> |+>/|->."""
    qc = QuantumCircuit(1, 1)
    if bit == 1:
        qc.x(0)          # |1>
    if basis == 1:
        qc.h(0)          # rotate to X basis (|+> or |->)
    return qc

def measure_in(qc, basis):
    """Append measurement in the chosen basis (H first for X basis)."""
    if basis == 1:
        qc.h(0)
    qc.measure(0, 0)
    return qc

def run_bits(circuits, simulator, aer_seed=None):
    """Run circuits with 1 shot each and return the measured bits.
    aer_seed makes the simulator's random measurement outcomes reproducible."""
    res = simulator.run(circuits, shots=1, memory=True, seed_simulator=aer_seed).result()
    return np.array([int(res.get_memory(i)[0]) for i in range(len(circuits))])

# ---------- 2. Eve: intercept-and-resend attack ----------
def eve_intercept(a_bits, a_bases, rate, rng, simulator, aer_seed=None):
    """Eve intercepts a fraction `rate` of qubits, measures in a random basis,
    and re-sends a fresh qubit prepared from her result."""
    n = len(a_bits)
    hit = rng.random(n) < rate
    e_bases = rng.integers(0, 2, n)
    idx = np.where(hit)[0]
    sent_bits, sent_bases = a_bits.copy(), a_bases.copy()
    if len(idx):
        circs = [measure_in(encode(a_bits[i], a_bases[i]), e_bases[i]) for i in idx]
        e_bits = run_bits(circs, simulator, aer_seed)
        sent_bits[idx], sent_bases[idx] = e_bits, e_bases[idx]  # resend
    return sent_bits, sent_bases, hit

# ---------- 3. Full protocol ----------
def bb84(n=1000, eve_rate=0.0, noise=None, seed=None, sample_frac=0.5):
    rng = np.random.default_rng(seed)
    sim = AerSimulator(noise_model=noise) if noise else SIM
    a_bits, a_bases = alice_prepare(n, rng)
    aer = None if seed is None else int(seed) * 7 + 1   # reproducible simulator seed
    s_bits, s_bases, hit = eve_intercept(a_bits, a_bases, eve_rate, rng, sim, aer)
    b_bases = rng.integers(0, 2, n)
    circs = [measure_in(encode(s_bits[i], s_bases[i]), b_bases[i]) for i in range(n)]
    b_bits = run_bits(circs, sim, None if aer is None else aer + 1)

    # Sifting: keep only positions where Alice and Bob used the same basis
    match = a_bases == b_bases
    a_key, b_key = a_bits[match], b_bits[match]

    # Publicly compare a random sample to estimate QBER, discard it
    m = len(a_key)
    sample = rng.random(m) < sample_frac
    errors = np.sum(a_key[sample] != b_key[sample])
    qber = errors / max(1, sample.sum())
    final_a, final_b = a_key[~sample], b_key[~sample]
    return dict(n=n, sifted=m, sampled=int(sample.sum()), qber=qber,
                key_a=final_a, key_b=final_b, secure=qber < 0.11,
                a_bits=a_bits, a_bases=a_bases, b_bases=b_bases, b_bits=b_bits)

def noise_model(p=0.02, ro=0.01):
    """Simple hardware-like noise: depolarizing gate error + readout error."""
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p, 1), ['x', 'h'])
    nm.add_all_qubit_readout_error(ReadoutError([[1-ro, ro], [ro, 1-ro]]))
    return nm

# ---------- 4. One-time pad with the shared key ----------
def otp(message_bytes, key_bits):
    kb = np.packbits(key_bits[: len(message_bytes) * 8])
    return bytes(m ^ k for m, k in zip(message_bytes, kb))


# ---------- Experiments ----------
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # A: no eavesdropper vs full attack
    r0 = bb84(2000, eve_rate=0.0, seed=7)
    r1 = bb84(2000, eve_rate=1.0, seed=7)
    print("EXPERIMENT A")
    for name, r in [("No Eve", r0), ("Eve intercepts 100%", r1)]:
        print(f"{name:20s} sifted={r['sifted']} sampled={r['sampled']} "
              f"QBER={r['qber']*100:.1f}% key={len(r['key_a'])} bits secure={r['secure']}")

    # B: QBER vs Eve's interception rate
    rates = np.linspace(0, 1, 11)
    mean = [np.mean([bb84(1000, p, seed=100 + t)['qber'] for t in range(5)]) * 100 for p in rates]
    print("\nEXPERIMENT B (mean QBER %)")
    for p, m in zip(rates * 100, mean):
        print(f"p={p:5.0f}%  QBER={m:5.1f}%")
    plt.figure(figsize=(8, 4.5))
    plt.plot(rates * 100, mean, 'o-', label='Measured QBER')
    plt.plot(rates * 100, rates * 25, '--', color='gray', label='Theory: 25% x p')
    plt.axhline(11, color='red', label='11% abort threshold')
    plt.xlabel("Eve's interception rate p (%)"); plt.ylabel("QBER (%)"); plt.legend(); plt.grid(alpha=.3)
    plt.savefig("qber_vs_eve_rate.png", dpi=150, bbox_inches="tight"); plt.close()

    # C: noise vs attack
    nm = noise_model()
    vals = [np.mean([bb84(1000, 0.0, seed=400 + t)['qber'] for t in range(5)]) * 100,
            np.mean([bb84(1000, 0.0, noise=nm, seed=200 + t)['qber'] for t in range(5)]) * 100,
            np.mean([bb84(1000, 1.0, noise=nm, seed=300 + t)['qber'] for t in range(5)]) * 100]
    print("\nEXPERIMENT C: ideal %.1f%%, noisy %.1f%%, noisy+Eve %.1f%%" % tuple(vals))
    plt.figure(figsize=(7, 4.5))
    plt.bar(['Ideal, no Eve', 'Noisy, no Eve', 'Noisy + Eve'], vals, color=['#1F9D6B', '#E08A00', '#D64545'])
    plt.axhline(11, color='red', ls='--'); plt.ylabel("QBER (%)")
    plt.savefig("noise_vs_attack.png", dpi=150, bbox_inches="tight"); plt.close()

    # D: one-time pad
    msg = b"QUANTUM SAFE"
    ct = otp(msg, r0['key_a'])
    print("\nEXPERIMENT D")
    print("Keys identical:", np.array_equal(r0['key_a'], r0['key_b']))
    print("Ciphertext (hex):", ct.hex())
    print("Bob decrypts   :", otp(ct, r0['key_b']).decode())
