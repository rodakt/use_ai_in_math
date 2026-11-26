"""Wycina z DAG-ów pracy m4 wersje czytelne na slajdach „Przykładowy workflow” i „Dwa warianty”:
warstwy 0–2 (definicje, LEM-01) i dwie ostatnie (twierdzenia), a środek zastępuje wykropkowaniem.
- img/dag-m4-llm.svg (8 warstw) → img/dag-m4-llm-wyciety.svg: bez warstw 3–5 (10 węzłów),
- img/dag-m4-lean.svg (6 warstw) → img/dag-m4-lean-wyciety.svg: bez warstwy 3 (LEM-02).
Pomija nagłówek i legendę oryginału, z plakietek Lean zostawia sam znak (✓, ✓*, ?, ax); krawędzie przechodzące przez wycięcie wygasają przy jego
brzegach. Oba wyniki mają ten sam rozmiar, więc na „Dwóch wariantach” stoją w tej samej skali.

Oryginały generuje workflow/render_dag.rb w repo pracy; tu tylko kadrowanie.

Użycie:
    python narzedzia/wytnij_dag.py
"""

import re
from pathlib import Path

KATALOG = Path(__file__).resolve().parent.parent
IMG = KATALOG / "img"

# kadry w układzie oryginału: warstwa k zaczyna się w x = 48 + 300k, węzeł ma 210 szer.;
# lewy kadr: warstwy 0–2 (do x 858) + 70 px wychodzących krawędzi, prawy: 70 px wchodzących
# krawędzi + dwie ostatnie warstwy
KADRY = [
    # źródło, cel, (y0, y1), lewy, prawy, podpis przerwy
    ("dag-m4-llm.svg", "dag-m4-llm-wyciety.svg", (222, 630), (38, 928), (1778, 2368), ("+10", "węzłów")),
    ("dag-m4-lean.svg", "dag-m4-lean-wyciety.svg", (170, 578), (38, 928), (1178, 1768), ("+1", "węzeł")),
]
PRZERWA = 90
WYGASANIE = 70
TLO = "#f8fafc"


def wytnij(zrodlo, cel, y, LEWY, PRAWY, podpis):
    Y0, Y1 = y
    svg = (IMG / zrodlo).read_text(encoding="utf-8")
    defs = re.search(r"<defs>.*?</defs>", svg, re.S).group(0)
    krawedzie = re.search(r'<g class="edges">.*?</g>', svg, re.S).group(0)
    wezly = re.search(r'<g class="nodes">.*?\n  </g>', svg, re.S).group(0)
    # większe napisy w węzłach niż w oryginale (prostokąty 210×66 je mieszczą)
    defs = defs.replace(
        "</style>",
        "  .node-id { font-size: 26px !important; }\n"
        "      .node-status { font-size: 20px !important; }\n"
        "      .formal-badge { font-size: 17px !important; }\n"
        "    </style>",
    )
    defs = defs.replace(
        "</defs>",
        f'  <linearGradient id="gas-w-prawo"><stop offset="0" stop-color="{TLO}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{TLO}"/></linearGradient>\n'
        f'    <linearGradient id="gas-w-lewo"><stop offset="0" stop-color="{TLO}"/>'
        f'<stop offset="1" stop-color="{TLO}" stop-opacity="0"/></linearGradient>\n  </defs>',
    )
    # napisy w węzłach o 3 px niżej: większy identyfikator nie najeżdża na plakietkę Lean
    wezly = wezly.replace('class="node-id" x="105" y="28"', 'class="node-id" x="105" y="31"')
    wezly = wezly.replace('class="node-status" x="105" y="51"', 'class="node-status" x="105" y="54"')
    # plakietki bez „Lean ” (wiersz na slajdzie i tak jest podpisany „z Leanem”): sam znak, większy
    wezly = re.sub(r'(<text class="formal-badge"[^>]*>)Lean ', r"\1", wezly)
    tresc = krawedzie + "\n" + wezly

    h = Y1 - Y0
    wl = LEWY[1] - LEWY[0]
    wp = PRAWY[1] - PRAWY[0]
    xp = wl + PRZERWA
    w = xp + wp
    srodek = wl + PRZERWA / 2
    wynik = f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- Wygenerowane przez narzedzia/wytnij_dag.py z img/{zrodlo}; nie edytować ręcznie. -->
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="DAG zależności pracy m4: pierwsze trzy i ostatnie dwie warstwy, środek pominięty">
  {defs}
  <rect width="{w}" height="{h}" rx="14" fill="{TLO}"/>
  <svg x="0" y="0" width="{wl}" height="{h}" viewBox="{LEWY[0]} {Y0} {wl} {h}">
{tresc}
  </svg>
  <svg x="{xp}" y="0" width="{wp}" height="{h}" viewBox="{PRAWY[0]} {Y0} {wp} {h}">
{tresc}
  </svg>
  <rect x="{wl - WYGASANIE}" y="0" width="{WYGASANIE}" height="{h}" fill="url(#gas-w-prawo)"/>
  <rect x="{xp}" y="0" width="{WYGASANIE}" height="{h}" fill="url(#gas-w-lewo)"/>
  <text x="{srodek}" y="{h / 2 - 4}" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" font-size="44" font-weight="700" fill="#64748b">⋯</text>
  <text x="{srodek}" y="{h / 2 + 30}" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" font-size="18" fill="#475569">{podpis[0]}</text>
  <text x="{srodek}" y="{h / 2 + 52}" text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" font-size="18" fill="#475569">{podpis[1]}</text>
</svg>
"""
    (IMG / cel).write_text(wynik, encoding="utf-8")
    print(f"img/{cel}: {w}×{h}")


def main():
    for kadr in KADRY:
        wytnij(*kadr)


if __name__ == "__main__":
    main()
