"""Trenuje LeNet-5 na MNIST i zapisuje to, czego potrzebuje slajd „LeNet-5” (skrypt z ../AI_math, rozszerzony):

- img/lenet-warstwa-1.png … -5.png: wagi każdej warstwy w jej naturalnym kształcie, piksel = liczba
  (filtry splotowe jako kafelki 5×5, warstwy połączeń jako macierze wyjścia × wejścia;
  pomarańcz = dodatnia, szarość = ujemna, skala osobno dla każdej warstwy; bez biasów),
- img/mnist-cyfry.png: kilka cyfr ze zbioru uczącego,
- img/lenet-test-*.png, img/lenet-blad-*.png: pierwsze cyfry zbioru testowego i najpewniejsze błędy sieci,
- img/lenet-droga-*.png: droga pierwszej cyfry testowej przez sieć (co wychodzi z każdego etapu;
  biel → granat = 0 → 99. percentyl wartości etapu),
  i w lenet.json jej ścieżka największych wkładów waga × wartość od wygranej cyfry wstecz,
- narzedzia/lenet.json: liczba parametrów (też w podziale na warstwy), trafność na zbiorze testowym,
  wymiary obrazów, odpowiedzi sieci na pokazane cyfry, liczba błędów i rozkład ich pewności.

Wyniki są commitowane; generuj_figury.py czyta je bez PyTorcha.
Środowisko: conda py312 (torch, torchvision, PIL). MNIST pobiera się do narzedzia/_mnist/ (nieśledzone);
tam też trafia wytrenowana sieć (lenet.pt) — gdy już jest, skrypt nie trenuje drugi raz.

Użycie:
    python narzedzia/trenuj_lenet.py
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import datasets, transforms

KATALOG = Path(__file__).resolve().parent.parent
DANE = KATALOG / "narzedzia" / "_mnist"
EPOKI = 5
CYFRY = 8
POMARANCZ, SZARY = np.array([184, 100, 26]), np.array([70, 70, 70])


def lenet5():
    """LeNet-5 (LeCun i in. 1998) w dzisiejszym zapisie: ReLU i max-pooling zamiast tanh i podpróbkowania."""
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(400, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10),
    )


def trenuj(uczacy, testowy):
    torch.manual_seed(2026)
    siec = lenet5()
    opt = torch.optim.Adam(siec.parameters(), lr=1e-3)
    blad = nn.CrossEntropyLoss()
    for epoka in range(EPOKI):
        siec.train()
        for x, y in torch.utils.data.DataLoader(uczacy, batch_size=64, shuffle=True):
            opt.zero_grad()
            blad(siec(x), y).backward()
            opt.step()   # w ← w − η·∂L/∂w (w wersji Adama)
        trafnosc = sprawdz(siec, testowy)
        print(f"epoka {epoka + 1}: trafność na zbiorze testowym {trafnosc:.2%}")
    return siec


@torch.no_grad()
def sprawdz(siec, testowy):
    siec.eval()
    dobre = 0
    for x, y in torch.utils.data.DataLoader(testowy, batch_size=1000):
        dobre += (siec(x).argmax(1) == y).sum().item()
    return dobre / len(testowy)


def koloruj(w):
    skala = np.percentile(np.abs(w), 99) or 1.0
    t = np.clip(w / skala, -1, 1)[..., None]
    return np.where(t >= 0, 255 + t * (POMARANCZ - 255), 255 - t * (SZARY - 255))


def kafelki(w):
    """Filtry splotowe (wyjście, wejście, 5, 5) jako siatka kafelków z odstępem 1 piksela:
    kolumna = filtr (kanał wyjściowy), wiersz = kanał wejściowy."""
    wyj, wej, k, _ = w.shape
    kolory = koloruj(w)
    plotno = np.full((wej * (k + 1) - 1, wyj * (k + 1) - 1, 3), 255.0)
    for o in range(wyj):
        for i in range(wej):
            plotno[i * (k + 1):i * (k + 1) + k, o * (k + 1):o * (k + 1) + k] = kolory[o, i]
    return plotno


def obrazy_warstw(siec):
    wagi = [m.weight.detach().numpy() for m in siec if isinstance(m, (nn.Conv2d, nn.Linear))]
    obrazy = [kafelki(w) for w in wagi[:2]] + [koloruj(w) for w in wagi[2:]]
    wymiary = []
    for i, obraz in enumerate(obrazy, 1):
        Image.fromarray(obraz.round().astype(np.uint8)).save(
            KATALOG / "img" / f"lenet-warstwa-{i}.png", optimize=True)
        wymiary.append([obraz.shape[1], obraz.shape[0]])
    return wymiary, [list(w.shape) for w in wagi]


def obraz_cyfr(uczacy):
    pasek = np.concatenate([255 - uczacy.data[i].numpy() for i in range(CYFRY)], axis=1)
    Image.fromarray(pasek.astype(np.uint8)).save(KATALOG / "img" / "mnist-cyfry.png", optimize=True)
    return [int(uczacy.targets[i]) for i in range(CYFRY)]


@torch.no_grad()
def przyklady(siec, testowy, ile_testowych=8, ile_bledow=4):
    """Odpowiedzi sieci na pierwsze cyfry zbioru testowego (bez wybierania) i najpewniejsze błędy.

    Pewność = prawdopodobieństwo (softmax) wybranej cyfry."""
    siec.eval()
    x = testowy.data.float().div(255).unsqueeze(1)
    y = testowy.targets
    pr = torch.softmax(siec(x), 1)
    pewnosc, odp = pr.max(1)
    bledy = (odp != y).nonzero().flatten()
    bledy = bledy[pewnosc[bledy].argsort(descending=True)]

    def zapisz(i, nazwa):
        Image.fromarray((255 - testowy.data[i].numpy()).astype(np.uint8)).save(
            KATALOG / "img" / nazwa, optimize=True)
        return {"indeks": int(i), "prawda": int(y[i]), "odpowiedz": int(odp[i]),
                "pewnosc": round(pewnosc[i].item(), 6), "plik": nazwa}

    pb = pewnosc[bledy]
    return {
        "testowe": [zapisz(i, f"lenet-test-{i}.png") for i in range(ile_testowych)],
        "bledy_najpewniejsze": [zapisz(int(i), f"lenet-blad-{k}.png") for k, i in enumerate(bledy[:ile_bledow])],
        "bledy_liczba": len(bledy),
        "bledy_pewnosc_ponad_90": int((pb > 0.9).sum()),
        "bledy_pewnosc_ponad_99": int((pb > 0.99).sum()),
        "bledy_pewnosci": [round(p, 6) for p in pb.tolist()],   # malejąco; do histogramu
        "trafne_pewnosc_ponad_99": int((pewnosc[odp == y] > 0.99).sum()),
        "trafne_liczba": int((odp == y).sum()),
    }


GRANAT = np.array([31, 78, 121])
# droga cyfry: skok między mapami w kolumnie (w pikselach mapy); po max-poolingu ten sam, więc mapa
# zmniejszona o połowę stoi w wierszu swojej mapy sprzed poolingu
SKOK = {"splot1": 32, "pool1": 32, "splot2": 12, "pool2": 12}


def koloruj_aktywacje(a):
    """Wartości po ReLU (≥ 0): biel → granat, skala osobno dla każdego etapu (99. percentyl dodatnich)."""
    skala = np.percentile(a[a > 0], 99) if (a > 0).any() else 1.0
    t = np.clip(a / skala, 0, 1)[..., None]
    return 255 + t * (GRANAT - 255)


def kolumna_map(mapy, skok):
    """Mapy (kanał, h, w) jedna pod drugą, co `skok` pikseli; tło białe."""
    c, h, w = mapy.shape
    plotno = np.full(((c - 1) * skok + h, w, 3), 255.0)
    kolory = koloruj_aktywacje(mapy)
    for i in range(c):
        plotno[i * skok:i * skok + h] = kolory[i]
    return plotno


@torch.no_grad()
def droga_cyfry(siec, testowy, indeks=0):
    """Co wychodzi z każdego etapu sieci dla jednej cyfry testowej (pierwszej, bez wybierania):
    img/lenet-droga-*.png i opis do lenet.json."""
    siec.eval()
    x = testowy.data[indeks].float().div(255)[None, None]
    etapy = {}
    for nazwa, k in [("splot1", 2), ("pool1", 3), ("splot2", 5), ("pool2", 6), ("pelna1", 9), ("pelna2", 11)]:
        etapy[nazwa] = siec[:k](x)[0].numpy()
    pr = torch.softmax(siec(x), 1)[0]
    pliki = {"wejscie": "lenet-droga-wejscie.png"}
    Image.fromarray((255 - testowy.data[indeks].numpy()).astype(np.uint8)).save(
        KATALOG / "img" / pliki["wejscie"], optimize=True)
    ksztalty = {}
    for nazwa, a in etapy.items():
        obraz = kolumna_map(a, SKOK[nazwa]) if a.ndim == 3 else koloruj_aktywacje(a[:, None])
        pliki[nazwa] = f"lenet-droga-{nazwa}.png"
        Image.fromarray(obraz.round().astype(np.uint8)).save(KATALOG / "img" / pliki[nazwa], optimize=True)
        ksztalty[nazwa] = list(a.shape)
    return {"droga": {"indeks": indeks, "prawda": int(testowy.targets[indeks]), "pliki": pliki,
                      "ksztalty": ksztalty, "skok": SKOK,
                      "pewnosci": [round(p, 6) for p in pr.tolist()],
                      "sciezka": sciezka_cyfry(siec, x, int(pr.argmax()))}}


@torch.no_grad()
def sciezka_cyfry(siec, x, cel, k84=3, k120=2):
    """Największe wkłady waga × wartość, od wyjścia `cel` wstecz (bez biasów).

    Część pełna: `k84` najsilniejszych z 84, od każdej `k120` z 120, od każdej z nich jeden piksel
    z map 5×5 po drugim poolingu. Część splotowa: tylko najsilniejszy z tych pikseli — który piksel
    przed poolingiem wygrał maksimum, okno 5×5 drugiego splotu na 6 mapach (wkład kanału = jego
    największy wkład), najsilniejszy piksel tego okna, jego maksimum przed pierwszym poolingiem
    i okno 5×5 pierwszego splotu na obrazie."""
    a = {n: siec[:k](x)[0].numpy() for n, k in
         [("splot1", 2), ("pool1", 3), ("splot2", 5), ("pool2", 6), ("pelna1", 9), ("pelna2", 11)]}
    w = [m.weight.detach().numpy() for m in siec if isinstance(m, (nn.Conv2d, nn.Linear))]
    zaokr = lambda v: round(float(v), 4)

    wk = w[4][cel] * a["pelna2"]
    do84 = [{"j": int(j), "wklad": zaokr(wk[j])} for j in np.argsort(-wk)[:k84]]
    do120 = []
    for e in do84:
        wk = w[3][e["j"]] * a["pelna1"]
        do120 += [{"j": int(j), "do": e["j"], "wklad": zaokr(wk[j])} for j in np.argsort(-wk)[:k120]]
    p2 = a["pool2"].reshape(-1)
    do400 = []
    for e in do120:
        wk = w[2][e["j"]] * p2
        j = int(np.argmax(wk))
        c, r, s = np.unravel_index(j, a["pool2"].shape)
        do400.append({"piksel": [int(c), int(r), int(s)], "do": e["j"], "wklad": zaokr(wk[j])})

    def wygrany(mapy, c, r, s):      # który piksel okna 2×2 dał maksimum
        okno = mapy[c, 2 * r:2 * r + 2, 2 * s:2 * s + 2]
        dr, ds = np.unravel_index(int(np.argmax(okno)), (2, 2))
        return [int(c), int(2 * r + dr), int(2 * s + ds)]

    c2, r2, s2 = max(do400, key=lambda e: e["wklad"])["piksel"]
    s2p = wygrany(a["splot2"], c2, r2, s2)
    okno = w[1][s2p[0]] * a["pool1"][:, s2p[1]:s2p[1] + 5, s2p[2]:s2p[2] + 5]   # (6, 5, 5)
    c1, dr, ds = np.unravel_index(int(np.argmax(okno)), okno.shape)
    p1 = [int(c1), s2p[1] + int(dr), s2p[2] + int(ds)]
    s1p = wygrany(a["splot1"], *p1)
    return {"cel": cel, "do84": do84, "do120": do120, "do400": do400,
            "pool2": [int(c2), int(r2), int(s2)], "splot2": s2p,
            "okno_pool1": [s2p[1], s2p[2]], "wklady_kanalow": [zaokr(v) for v in okno.reshape(6, -1).max(1)],
            "pool1": p1, "splot1": s1p, "okno_wejscia": [s1p[1] - 2, s1p[2] - 2]}


if __name__ == "__main__":
    torch.set_num_threads(8)
    przeksztalc = transforms.ToTensor()
    uczacy = datasets.MNIST(DANE, train=True, download=True, transform=przeksztalc)
    testowy = datasets.MNIST(DANE, train=False, download=True, transform=przeksztalc)
    zapis = DANE / "lenet.pt"
    if zapis.exists():
        siec = lenet5()
        siec.load_state_dict(torch.load(zapis))
    else:
        siec = trenuj(uczacy, testowy)
        torch.save(siec.state_dict(), zapis)
    trafnosc = sprawdz(siec, testowy)
    n = sum(p.numel() for p in siec.parameters())
    wymiary, ksztalty = obrazy_warstw(siec)
    etykiety = obraz_cyfr(uczacy)
    opis = {
        "parametry": n,
        "trafnosc_testowa": round(trafnosc, 4),
        "epoki": EPOKI,
        "obrazy_uczace": len(uczacy),
        "obrazy_testowe": len(testowy),
        "warstwy_png": wymiary,
        "warstwy_ksztalt": ksztalty,
        "cyfry": etykiety,
        "parametry_warstw": [sum(p.numel() for p in m.parameters())
                             for m in siec if isinstance(m, (nn.Conv2d, nn.Linear))],
    } | przyklady(siec, testowy) | droga_cyfry(siec, testowy)
    (KATALOG / "narzedzia" / "lenet.json").write_text(json.dumps(opis, indent=2) + "\n", encoding="utf-8")
    print(f"LeNet-5: {n} parametrów, trafność {trafnosc:.2%}; obrazy warstw {wymiary}; cyfry {etykiety}")
