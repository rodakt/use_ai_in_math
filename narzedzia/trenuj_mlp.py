"""Mikro-sieć 1 → 4 → 1 (ReLU) dopasowana do sin(2πx) na [0, 1]: dane do slajdu „Mała sieć: regresja”.

f(x) = Σ_i v_i · ReLU(w_i x + b_i) + c, 13 parametrów; L(θ) = średnia z (f(x_k) − y_k)² po 20 punktach.
Spadek gradientu (Adam, cała porcja danych naraz), gradient liczony ręcznie. Przy tak małej sieci trening
z losowego startu czasem utyka (neuron „umiera”: ReLU stale 0 na danych), więc startów jest kilka i bierzemy
najlepszy; ile startów utknęło, zapisuje się w JSON. Załamania startują losowo w [0, 1] (przy biasach 0
wszystkie zaczynają w x = 0 i utyka prawie każdy start).

Wynik: narzedzia/mlp.json (commitowany; generuj_figury.py czyta go bez numpy).
Środowisko: conda py312 (numpy).

Użycie:
    python narzedzia/trenuj_mlp.py
"""

import json
from pathlib import Path

import numpy as np

KATALOG = Path(__file__).resolve().parent.parent
UKRYTE, PUNKTY, KROKI, STARTY = 4, 20, 20000, 20
ETA = 0.01


def relu(z):
    return np.maximum(z, 0)


def trenuj(ziarno, x, y):
    rng = np.random.default_rng(ziarno)
    # start: wagi z N(0, 1), załamania (x = −b/w) losowo w [0, 1] — przy biasach 0 wszystkie startują
    # w x = 0 i większość startów utyka; wyjście małe
    w = rng.normal(0, 1, UKRYTE)
    p = {"w": w, "b": -w * rng.uniform(0, 1, UKRYTE),
         "v": rng.normal(0, 1 / np.sqrt(UKRYTE), UKRYTE), "c": np.zeros(1)}
    m = {k: np.zeros_like(a) for k, a in p.items()}
    s = {k: np.zeros_like(a) for k, a in p.items()}
    b1, b2 = 0.9, 0.999
    for t in range(1, KROKI + 1):
        z = np.outer(x, p["w"]) + p["b"]          # (n, 4)
        h = relu(z)
        f = h @ p["v"] + p["c"]
        r = 2 * (f - y) / len(x)                    # ∂L/∂f
        g = {"v": h.T @ r, "c": np.array([r.sum()])}
        dz = np.outer(r, p["v"]) * (z > 0)
        g["w"], g["b"] = dz.T @ x, dz.sum(0)
        for k in p:                                 # Adam
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            s[k] = b2 * s[k] + (1 - b2) * g[k] ** 2
            p[k] -= ETA * (m[k] / (1 - b1 ** t)) / (np.sqrt(s[k] / (1 - b2 ** t)) + 1e-8)
    f = relu(np.outer(x, p["w"]) + p["b"]) @ p["v"] + p["c"]
    return p, float(np.mean((f - y) ** 2))


def main():
    x = np.linspace(0, 1, PUNKTY)
    y = np.sin(2 * np.pi * x)
    wyniki = [trenuj(z, x, y) for z in range(STARTY)]
    straty = [L for _, L in wyniki]
    najl = int(np.argmin(straty))
    p, L = wyniki[najl]
    # neurony w kolejności załamań (x = −b/w), żeby rysunek czytał się od lewej
    zal = np.where(p["w"] != 0, -p["b"] / np.where(p["w"] != 0, p["w"], 1), np.inf)
    kol = np.argsort(zal)
    p = {k: (a[kol] if k != "c" else a) for k, a in p.items()}
    siatka = np.linspace(0, 1, 201)
    skladniki = p["v"] * relu(np.outer(siatka, p["w"]) + p["b"])
    opis = {
        "ukryte": UKRYTE, "punkty": PUNKTY, "kroki": KROKI, "eta": ETA,
        "parametry": 3 * UKRYTE + 1,
        "starty": STARTY, "ziarno": najl, "strata": round(L, 5),
        "straty_startow": [round(v, 4) for v in straty],
        "utkniete": int(sum(v > 0.02 for v in straty)),   # MSE > 0,02: wyraźnie gorsze dopasowanie (≥ 10× najlepszy)
        "w": [round(float(v), 3) for v in p["w"]], "b": [round(float(v), 3) for v in p["b"]],
        "v": [round(float(v), 3) for v in p["v"]], "c": round(float(p["c"][0]), 3),
        "zalamania": [round(float(v), 4) for v in -p["b"] / p["w"]],
        "x": [round(float(v), 4) for v in x], "y": [round(float(v), 4) for v in y],
        "siatka": [round(float(v), 4) for v in siatka],
        "f": [round(float(v), 4) for v in skladniki.sum(1) + p["c"][0]],
        "skladniki": [[round(float(v), 4) for v in kol_] for kol_ in skladniki.T],
    }
    (KATALOG / "narzedzia" / "mlp.json").write_text(json.dumps(opis) + "\n", encoding="utf-8")
    print(f"MLP 1→{UKRYTE}→1: najlepszy start {najl}, MSE {L:.5f}; utknęło {opis['utkniete']}/{STARTY}; "
          f"straty {opis['straty_startow']}")
    print(f"w={opis['w']} b={opis['b']} v={opis['v']} c={opis['c']} załamania={opis['zalamania']}")


if __name__ == "__main__":
    main()
