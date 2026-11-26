"""Rozkłady następnego tokenu małego otwartego modelu językowego (dane do slajdów części 1).

Dla zdania znanego (twierdzenie Pitagorasa) i zmyślonego („twierdzenie Kowalskiego”) zapisuje:
podział zdania na tokeny, pięć najbardziej prawdopodobnych następnych tokenów, entropię rozkładu,
dla znanego zdania dalszy ciąg wybierany zachłannie (z prawdopodobieństwem każdego wybranego
tokenu), a dla zmyślonego dokończenia losowane z rozkładu modelu (temperatura 1, ziarna 0–3,
bez wybierania).

Wynik: narzedzia/tokeny.json (commitowany; figury generuje narzedzia/generuj_figury.py).

Użycie (środowisko z torch i transformers, np. py312):
    python narzedzia/rozklad_tokenow.py
Model pobiera się z Hugging Face przy pierwszym uruchomieniu (ok. 3 GB).
"""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B"  # model bazowy (bez dostrajania do rozmowy)
ZNANE = ("Twierdzenie Pitagorasa mówi, że w trójkącie prostokątnym suma kwadratów "
         "długości przyprostokątnych jest równa")
ZMYSLONE = "Twierdzenie Kowalskiego o rozmaitościach udowodnił w 1987 roku"
WYJSCIE = Path(__file__).resolve().parent / "tokeny.json"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
model.eval()


def koduj(tekst):
    return tok(tekst, return_tensors="pt")


def rozklad(ids):
    with torch.no_grad():
        return torch.softmax(model(ids).logits[0, -1].double(), -1)


def opis(zdanie, k=5):
    enc = koduj(zdanie)
    ids = enc.input_ids
    pr = rozklad(ids)
    v, i = pr.topk(k)
    return {
        "zdanie": zdanie,
        "tokeny": [tok.decode([t]) for t in ids[0]],
        "nastepne": [[tok.decode([b]), round(a.item(), 4)] for a, b in zip(v, i)],
        "entropia_bity": round(-(pr * torch.log2(pr.clamp_min(1e-300))).sum().item(), 2),
    }


def zachlannie(zdanie, n=8):
    ids = koduj(zdanie).input_ids
    ciag = []
    for _ in range(n):
        pr = rozklad(ids)
        p, t = pr.max(-1)
        ciag.append([tok.decode([t.item()]), round(p.item(), 4)])
        ids = torch.cat([ids, t.view(1, 1)], dim=1)
    return ciag


def losowo(zdanie, ziarna=range(4), n=12):
    enc = koduj(zdanie)
    wyniki = []
    for z in ziarna:
        torch.manual_seed(z)
        out = model.generate(**enc, max_new_tokens=n, do_sample=True, temperature=1.0, top_p=1.0,
                             top_k=0, pad_token_id=tok.eos_token_id)
        wyniki.append({"ziarno": z, "tekst": tok.decode(out[0][enc.input_ids.shape[1]:])})
    return wyniki


dane = {
    "model": MODEL,
    "znane": opis(ZNANE) | {"dalej_zachlannie": zachlannie(ZNANE)},
    "zmyslone": opis(ZMYSLONE) | {"dokonczenia": losowo(ZMYSLONE)},
}
WYJSCIE.write_text(json.dumps(dane, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(dane, ensure_ascii=False, indent=1))
