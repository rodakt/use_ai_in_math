"""Generuje figury do slajdów: zadanie demo (z demo-automorfizmy/zadanie.json), software 1.0 i 2.0,
LeNet-5 (z narzedzia/lenet.json i img/, które tworzy narzedzia/trenuj_lenet.py), rozkłady
następnego tokenu (z narzedzia/tokeny.json, które tworzy narzedzia/rozklad_tokenow.py) i pozostałe.

Wyniki trafiają do figury/ i są commitowane, bo render ma działać bez Pythona.
Wywodzi się z narzedzia/generuj_figury.py w ../AI_math (tam pozostałe figury).

Użycie:
    python narzedzia/generuj_figury.py
"""

import base64
import html
import json
import math
from fractions import Fraction
from pathlib import Path

KATALOG = Path(__file__).resolve().parent.parent
FIGURY = KATALOG / "figury"


def zapisz_figure(nazwa, svg):
    (FIGURY / nazwa).write_text(
        "<!-- wygenerowane przez narzedzia/generuj_figury.py; nie edytować ręcznie -->\n\n"
        "```{=html}\n" + svg + "\n```\n",
        encoding="utf-8",
    )



ZADANIE_DEMO = KATALOG / "demo-automorfizmy" / "zadanie.json"


def demo_zadanie():
    """Zadanie demo: punkty p_i (litery) i strzałki p_i → q_i z demo-automorfizmy/zadanie.json.

    Po wpisaniu punktów na wykład do zadanie.json wystarczy uruchomić generator ponownie."""
    dane = json.loads(ZADANIE_DEMO.read_text(encoding="utf-8"))
    P = [tuple(float(Fraction(t)) for t in p) for p in dane["punkty_p"]]
    Q = [tuple(float(Fraction(t)) for t in q) for q in dane["punkty_q"]]
    m = len(P)
    W, H, M = 560, 460, 60
    xs = [x for x, _ in P + Q]
    ys = [y for _, y in P + Q]
    skala = min((W - 2 * M) / ((max(xs) - min(xs)) or 1), (H - 2 * M) / ((max(ys) - min(ys)) or 1))
    x0 = (W - skala * (max(xs) - min(xs))) / 2
    y0 = (H - skala * (max(ys) - min(ys))) / 2
    px = lambda p: (x0 + skala * (p[0] - min(xs)), H - y0 - skala * (p[1] - min(ys)))
    litery = "ABCDEFGHIJ"
    linie = [f'<svg viewBox="0 0 {W} {H}" class="demo-zadanie" role="img" aria-label="Zadanie demo: {m} punktów '
             'i strzałki wskazujące, dokąd ma przejść każdy z nich">',
             '<defs><marker id="demo-grot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1f4e79"/></marker></defs>']
    r = 11
    sx0 = sum(px(p)[0] for p in P) / m  # środek układu w pikselach
    sy0 = sum(px(p)[1] for p in P) / m
    for p, q in zip(P, Q):
        (ax, ay), (bx, by) = px(p), px(q)
        d = math.hypot(bx - ax, by - ay)
        if d < 1:
            continue
        ux, uy = (bx - ax) / d, (by - ay) / d
        # łuk wygięty na zewnątrz od środka układu (cykle na trójkątach nie krzyżują się);
        # gdy środek leży na cięciwie (zamiana A↔C), w prawo od kierunku ruchu
        wyg = 0.18 * d
        mx, my = (ax + bx) / 2, (ay + by) / 2
        nx, ny = uy, -ux
        if (mx - sx0) * nx + (my - sy0) * ny < -1e-6:
            nx, ny = -nx, -ny
        cx, cy = mx + nx * wyg, my + ny * wyg
        # początek i koniec skrócone o promień punktu, wzdłuż stycznych do łuku
        def skroc(sx, sy, tx, ty, o):
            dd = math.hypot(tx - sx, ty - sy)
            return sx + (tx - sx) / dd * o, sy + (ty - sy) / dd * o
        sx, sy = skroc(ax, ay, cx, cy, r + 3)
        ex, ey = skroc(bx, by, cx, cy, r + 5)
        linie.append(f'<path d="M{sx:.1f},{sy:.1f} Q{cx:.1f},{cy:.1f} {ex:.1f},{ey:.1f}" class="strzalka" '
                     'fill="none" stroke="#1f4e79" stroke-width="3" marker-end="url(#demo-grot)"/>')
    for i, p in enumerate(P):
        x, y = px(p)
        # litera na zewnątrz od środka układu
        dx, dy = x - sx0, y - sy0
        dd = math.hypot(dx, dy)
        dx, dy = (dx / dd, dy / dd) if dd > 1 else (-0.7, -0.7)
        lx, ly = x + 30 * dx, y + 30 * dy + 10
        linie.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="punkt"/>'
                     f'<text x="{lx:.1f}" y="{ly:.1f}" class="litera">{litery[i]}</text>')
    for q in Q:
        if q not in P:
            x, y = px(q)
            linie.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="cel"/>')
    linie.append("</svg>")
    zapisz_figure("_demo-zadanie.md", "\n".join(linie))
    (FIGURY / "_demo-stopien.md").write_text(
        "<!-- wygenerowane przez narzedzia/generuj_figury.py; nie edytować ręcznie -->\n\n"
        f"znana konstrukcja: stopień $(m-1)^2 = {(m - 1) ** 2}$ · czy da się niżej?\n", encoding="utf-8")
    print(f"demo: {m} punktów, konstrukcja bazowa stopnia {(m - 1) ** 2} -> figury/_demo-zadanie.md, _demo-stopien.md")


TOKENY = KATALOG / "narzedzia" / "tokeny.json"
SKALA_SLUPKA = 22  # długość słupka 100% w em (wspólna skala obu slajdów)


def procent(p):
    """Prawdopodobieństwo po polsku: 95%, 99,9%, 4,9%, 0,3%. Duże obcięte w dół, żeby 0,9996
    nie udawało 100%."""
    if p >= 0.995:
        return f"{math.floor(1000 * p) / 10:.1f}%".replace(".", ",")
    if p >= 0.095:
        return f"{math.floor(100 * p)}%"
    return f"{100 * p:.1f}%".replace(".", ",")


def chip(token, klasa="tk"):
    return f'<span class="{klasa}">{html.escape(token)}</span>'


def etykieta(token):
    s = token.strip()
    return html.escape(s) if s else "␣"


def slupki(nastepne, wyrozniony=True):
    """Pięć najbardziej prawdopodobnych tokenów i reszta; skala 0–100% wspólna dla slajdów."""
    wiersze = []
    for j, (tk, p) in enumerate(nastepne):
        klasa = "slupek wybrany" if (j == 0 and wyrozniony) else "slupek"
        wiersze.append(f'<div class="wiersz"><span class="et">{etykieta(tk)}</span>'
                       f'<span class="tor"><span class="{klasa}" style="width:{SKALA_SLUPKA * p:.2f}em"></span>'
                       f'<span class="pr">{procent(p)}</span></span></div>')
    reszta = 1 - sum(p for _, p in nastepne)
    wiersze.append(f'<div class="wiersz reszta"><span class="et">pozostałe</span>'
                   f'<span class="tor"><span class="slupek" style="width:{SKALA_SLUPKA * reszta:.2f}em"></span>'
                   f'<span class="pr">{procent(reszta)}</span></span></div>')
    return '<div class="slupki">' + "".join(wiersze) + "</div>"


def zdanie_tokeny(tokeny):
    """Chipy tokenów; wiersz może się złamać tylko przed tokenem zaczynającym nowe słowo."""
    return "".join(("<wbr>" if t.startswith(" ") else "") + chip(t) for t in tokeny)


def tokeny_slajdy():
    """Dwa slajdy części 1: rozkład dla zdania znanego (z dalszym ciągiem zachłannym)
    i dla zmyślonego (z czterema losowymi dokończeniami)."""
    dane = json.loads(TOKENY.read_text(encoding="utf-8"))
    znane, zmysl = dane["znane"], dane["zmyslone"]
    model = dane["model"].split("/")[-1]
    zrodlo = lambda co: f'\n<div class="zrodlo-tokenow">{co} z modelu {model}, uruchomionego lokalnie</div>'

    zdanie = zdanie_tokeny(znane["tokeny"])
    dalej = "".join(f'<span class="krok">{chip(t, "tk nowy")}<small>{procent(p)}</small></span>'
                    for t, p in znane["dalej_zachlannie"])
    tekst = (f'<div class="opis-tokeny">zdanie podzielone na tokeny:</div>\n'
             f'<div class="zdanie-tokeny">{zdanie}<span class="kursor">▮</span></div>\n'
             f'{slupki(znane["nastepne"])}\n'
             f'<div class="dalej-tokeny"><span class="opis">i dalej, zawsze najbardziej prawdopodobny:</span>{dalej}</div>'
             + zrodlo("prawdziwe rozkłady"))
    zapisz_figure("_token-znane.md", tekst)

    zdanie = zdanie_tokeny(zmysl["tokeny"])
    dok = []
    for d in zmysl["dokonczenia"]:
        s = d["tekst"]
        for koniec in (".", "\n", " ("):
            if koniec in s:
                s = s[:s.index(koniec)]
        dok.append(f"<li>… {html.escape(s.strip())}</li>")
    tekst = (f'<div class="zdanie-tokeny">{zdanie}<span class="kursor">▮</span></div>\n'
             f'{slupki(zmysl["nastepne"], wyrozniony=False)}\n'
             f'<div class="dokonczenia"><div class="opis">cztery losowania z tego rozkładu:</div>'
             f'<ul>{"".join(dok)}</ul></div>'
             + zrodlo("prawdziwy rozkład i losowania"))
    zapisz_figure("_token-zmyslone.md", tekst)
    print(f"tokeny: {dane['model']} -> figury/_token-znane.md, _token-zmyslone.md")


def pretrening_rl():
    """Dwa etapy uczenia modelu: pretrening na tekstach i uczenie ze wzmocnieniem ze sprawdzarką.
    Granat: wkład ludzi (teksty, zadania, sprawdzarka), pomarańcz: model."""
    G, P = "#1f4e79", "#a65a17"
    s = ['<svg viewBox="0 0 1180 500" class="etapy" role="img" aria-label="Pretrening: teksty ludzi uczą model '
         'przewidywać następny token. Uczenie ze wzmocnieniem: zadanie, model, rozwiązanie, sprawdzarka, nagroda '
         'wraca do modelu; program sprawdza wynik liczbowy, testy kodu, dowód w Leanie; inny model ocenia dowód w języku naturalnym">',
         f'<defs><marker id="et-grot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
         f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>',
         '<text x="20" y="40" class="etap">1. PRETRENING</text>',
         '<text x="580" y="40" class="etap">2. UCZENIE ZE WZMOCNIENIEM</text>',
         '<line x1="535" y1="20" x2="535" y2="490" class="podzial"/>',
         # etap 1
         f'<rect x="20" y="170" width="230" height="140" rx="8" fill="#fff" stroke="{G}" stroke-width="3"/>',
         '<text x="135" y="210" class="napis mocny granat">teksty ludzi</text>',
         '<text x="135" y="248" class="napis">internet, książki,</text>',
         '<text x="135" y="282" class="napis">prace, kod</text>',
         '<line x1="250" y1="240" x2="298" y2="240" class="strz"/>',
         f'<rect x="300" y="200" width="180" height="80" rx="8" fill="{P}"/>',
         '<text x="390" y="250" class="napis mocny bialy">model</text>',
         '<text x="390" y="330" class="napis">przewiduje</text>',
         '<text x="390" y="362" class="napis">następny token</text>',
         # etap 2
         f'<rect x="580" y="70" width="150" height="64" rx="8" fill="#fff" stroke="{G}" stroke-width="3"/>',
         '<text x="655" y="111" class="napis granat">zadanie</text>',
         '<line x1="655" y1="134" x2="655" y2="198" class="strz"/>',
         f'<rect x="580" y="200" width="150" height="80" rx="8" fill="{P}"/>',
         '<text x="655" y="250" class="napis mocny bialy">model</text>',
         '<line x1="730" y1="240" x2="858" y2="240" class="strz"/>',
         f'<rect x="860" y="200" width="210" height="80" rx="8" fill="#fff" stroke="{P}" stroke-width="3"/>',
         '<text x="965" y="250" class="napis pomarancz">rozwiązanie</text>',
         '<line x1="965" y1="280" x2="965" y2="338" class="strz"/>',
         f'<rect x="860" y="340" width="210" height="80" rx="8" fill="{G}"/>',
         '<text x="965" y="390" class="napis mocny bialy">sprawdzarka</text>',
         '<path d="M860,380 H655 V284" fill="none" class="strz"/>',
         '<text x="760" y="368" class="napis maly">nagroda</text>',
         '<text x="580" y="458" class="napis maly lewy"><tspan class="granat-mocny">program sprawdza:</tspan> wynik liczbowy, testy kodu, dowód w Leanie</text>',
         '<text x="580" y="492" class="napis maly lewy"><tspan class="granat-mocny">inny model ocenia:</tspan> dowód w języku naturalnym</text>',
         '</svg>']
    zapisz_figure("_etapy-uczenia.md", "\n".join(s))
    print("etapy uczenia -> figury/_etapy-uczenia.md")


# --- część 2: praktyka narzędzi ----------------------------------------------

# Przebieg jednego wykonawcy z próby demo 20.11.2026 (~/demo-przebiegi/1120-092109-proba,
# logi/iter01_zad3.jsonl): 13 wywołań narzędzi, 193 s, 0,68 USD wg cen API. Kroki streszczone,
# cytaty dosłowne.
# Różnice czatu i agenta (wiersz: cecha, czat, agent); granica się zaciera, zastrzeżenie w notatkach.
CZAT_AGENT = [
    ("gdzie", "przeglądarka", "terminal, aplikacja, VS Code; na komputerze użytkownika"),
    ("widzi", "to, co wklei użytkownik", "cały katalog projektu"),
    ("robi", "odpowiada tekstem", "pisze pliki, uruchamia Sage, Pythona, LaTeX, Leana, git"),
    ("sprawdza", "<em>użytkownik</em>", "sam, narzędziami; <em>użytkownik</em> sprawdza wynik"),
    ("trwa", "sekundy", "minuty, godziny"),
]


def czat_agent():
    """Tabela różnic czatu i agenta oraz jedna linijka z prawdziwego przebiegu wykonawcy w próbie demo."""
    wiersze = "".join(f'<tr><th>{c}</th><td>{cz}</td><td>{ag}</td></tr>' for c, cz, ag in CZAT_AGENT)
    tekst = f'''<div class="czat-agent">
<table><thead><tr><th></th><th>CZAT</th><th>AGENT <span>Claude Code, Codex</span></th></tr></thead>
<tbody>{wiersze}</tbody></table>
<div class="proba">Próba demo, jeden wykonawca: 13 wywołań narzędzi · 3 min · 0,68 USD</div>
<div class="slownik"><p><b>agent</b> = model + program, który wykonuje jego prośby o narzędzia i oddaje mu wyniki</p><p><b>sesja</b> = jedno uruchomienie agenta: własny kontekst, start od zera</p></div>
</div>'''
    zapisz_figure("_czat-agent.md", tekst)
    print("czat a agent -> figury/_czat-agent.md")


# Historia commitów próby demo 20.11.2026 (git log --shortstat w ~/demo-przebiegi/1120-092109-proba):
# (etap, godzina, liczba zmienionych plików). Commity robił skrypt sterujący (run.sh), nie agenci.
COMMITY_DEMO = [("etap 0", "09:21", 43), ("it. 1", "09:26", 53), ("it. 2", "09:40", 39),
                ("it. 3", "09:51", 37), ("it. 4", "10:00", 41), ("it. 5", "10:08", 34),
                ("wyniki", "10:09", 9), ("raport", "10:11", 18)]
PLIKI_RECZNIE = ["artykul.tex", "artykul_v2.tex", "artykul_final.tex", "artykul_final_popr.tex"]
ROLE_GITA = [("przed zadaniem:", "punkt kontrolny, jeden ruch wstecz"),
             ("po zadaniu:", "diff, czyli co agent naprawdę zmienił, a nie co raportuje"),
             ("historia:", "następna sesja wie, co zrobiono")]


def git_role():
    """Wersje nadawane nazwami plików obok prawdziwej historii commitów próby demo;
    pod spodem trzy role gita w pracy z agentem."""
    W, H = 1180, 560
    s = [f'<svg viewBox="0 0 {W} {H}" class="git-agent" role="img" aria-label="Po lewej wersje pliku '
         'nadawane nazwami, po prawej osiem commitów próby demo z liczbą zmienionych plików; pod spodem '
         'trzy role gita w pracy z agentem">']
    s.append('<text x="0" y="30" class="kol">DZIŚ</text>')
    for i, nazwa in enumerate(PLIKI_RECZNIE):
        s.append(f'<text x="0" y="{86 + i * 42}" class="plik">{nazwa}</text>')
    s.append('<text x="0" y="290" class="opis">ręcznie: jeden plik, kilka wersji</text>')
    s.append('<line x1="455" y1="8" x2="455" y2="300" class="podzial"/>')
    x0, x1, y = 520, 1140, 150
    s.append(f'<text x="{x0 - 30}" y="30" class="kol agent">Z AGENTEM</text>')
    s.append(f'<text x="{x0 - 30}" y="80" class="opis-mocny">próba demo: 8 punktów kontrolnych w 50 minut</text>')
    s.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" class="os"/>')
    dx = (x1 - x0) / (len(COMMITY_DEMO) - 1)
    for i, (et, godz, n) in enumerate(COMMITY_DEMO):
        x = x0 + i * dx
        s.append(f'<circle cx="{x:.0f}" cy="{y}" r="11" class="commit"/>')
        s.append(f'<text x="{x:.0f}" y="{y + 42}" class="etykieta">{et}</text>')
        s.append(f'<text x="{x:.0f}" y="{y + 76}" class="liczba">{n}</text>')
    s.append(f'<text x="{x1 + 20}" y="{y + 112}" class="opis prawa">zmienione pliki (skrypty, notatki, wyniki)</text>')
    s.append(f'<line x1="0" y1="330" x2="{W}" y2="330" class="podzial"/>')
    for i, (kiedy, co) in enumerate(ROLE_GITA):
        yy = 380 + i * 46
        s.append(f'<text x="0" y="{yy}" class="rola"><tspan class="nr">{i + 1}</tspan> '
                 f'<tspan class="kiedy">{kiedy}</tspan> {co}</text>')
    s.append(f'<text x="{W / 2:.0f}" y="{H - 12}" class="puenta">Komendy obsługuje agent; autor czyta diff</text>')
    s.append("</svg>")
    zapisz_figure("_git-role.md", "\n".join(s))
    print("git: wersje i role -> figury/_git-role.md")


# Próba demo 24.11.2026 (~/demo-przebiegi/1124-145322-test, logi/*.jsonl; logów nie ma w repo):
# kontekst wczytany w każdym kroku jednej sesji wykonawcy (iter04_zad1: input + cache_read +
# cache_creation z usage każdej wiadomości) i sumy dla całej próby (z pól "result" 21 sesji).
LIMITY_SESJA = [26093, 30073, 32849, 34185, 34506, 36479, 37626, 38816, 40105, 40538, 41053,
                41721, 42876, 43488, 43643, 44766, 45481, 45790, 46191, 46980, 47234]
LIMITY_SESJA_NAPISANE = 10826
LIMITY_PROBA = {"sesje": 21, "wczytane": 8386150, "napisane": 211715}


def limity():
    """Limity i kontekst: schodki kontekstu jednej sesji (każdy krok wczytuje cały kontekst),
    schemat okien limitu i proporcja wczytane : napisane w całej próbie."""
    W, H = 1180, 590
    s = [f'<svg viewBox="0 0 {W} {H}" class="limity" role="img" aria-label="Kontekst wczytywany w każdym '
         'z 21 wywołań modelu w sesji jednego wykonawcy rośnie od 26 do 47 tysięcy tokenów; okna limitu 5-godzinne; '
         'w całej próbie wczytane 8,4 mln tokenów, napisane 0,2 mln">']
    # --- lewy panel: schodki ---
    x0, x1, yb, yt = 70, 640, 330, 110          # oś x, dół i góra obszaru (yt = 60 tys.)
    skala = (yb - yt) / 60000
    n = len(LIMITY_SESJA)
    kw = (x1 - x0) / n
    start = LIMITY_SESJA[0]
    s.append('<text x="0" y="28" class="pyta">jedna sesja wykonawcy (8 min):</text>')
    s.append('<text x="0" y="58" class="pyta">kontekst przy każdym wywołaniu modelu</text>')
    for t in (0, 20000, 40000, 60000):
        y = yb - t * skala
        s.append(f'<line x1="{x0}" y1="{y:.0f}" x2="{x1}" y2="{y:.0f}" class="siatka"/>')
        s.append(f'<text x="{x0 - 10}" y="{y + 8:.0f}" class="os-l">{t // 1000}</text>')
    s.append(f'<text x="{x0 - 10}" y="{yt - 22}" class="os-l">tys.</text>')
    for k, v in enumerate(LIMITY_SESJA):
        bx, bw = x0 + k * kw + 1, kw - 2
        hs, hv = start * skala, v * skala
        s.append(f'<rect x="{bx:.1f}" y="{yb - hs:.1f}" width="{bw:.1f}" height="{hs:.1f}" class="start"/>')
        r = min(4, hv - hs)
        top = yb - hv
        s.append(f'<path d="M{bx:.1f},{yb - hs - 2:.1f} V{top + r:.1f} Q{bx:.1f},{top:.1f} {bx + r:.1f},{top:.1f} '
                 f'H{bx + bw - r:.1f} Q{bx + bw:.1f},{top:.1f} {bx + bw:.1f},{top + r:.1f} V{yb - hs - 2:.1f} Z" '
                 'class="wzrost"/>')
    s.append(f'<line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" class="os"/>')
    s.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{yb + 32}" class="os-x">wywołanie modelu 1 … {n}</text>')
    ys = yb - start * skala / 2
    s.append(f'<text x="{x0 + 12}" y="{ys + 8:.0f}" class="napis-start">start: instrukcje, narzędzia</text>')
    s.append(f'<text x="{x0 + 12}" y="{yb - 54000 * skala:.0f}" class="napis-wzrost">+ to, co sesja przeczytała i napisała</text>')
    suma = sum(LIMITY_SESJA)
    s.append(f'<text x="0" y="{yb + 80}" class="wniosek">razem wczytane: {tysiace(round(suma / 1000))} tys. tokenów; '
             f'napisane: {round(LIMITY_SESJA_NAPISANE / 1000)} tys.</text>')
    s.append(f'<text x="0" y="{yb + 116}" class="przypis">pojemność kontekstu: do ok. 1 mln tokenów; '
             'po zapełnieniu agent streszcza sesję, szczegóły giną</text>')
    # --- prawy panel: okna limitu (schemat) ---
    px0, px1, pyb, pyt = 730, 1170, 330, 130
    okno = (px1 - px0) / 3
    s.append(f'<text x="{px0 - 20}" y="28" class="pyta">limit użycia (schemat)</text>')
    s.append(f'<line x1="{px0}" y1="{pyt}" x2="{px1}" y2="{pyt}" class="sufit"/>')
    s.append(f'<text x="{px1}" y="{pyt - 12}" class="os-p">limit okna</text>')
    for i in range(1, 3):
        xo = px0 + i * okno
        s.append(f'<line x1="{xo:.0f}" y1="{pyt - 4}" x2="{xo:.0f}" y2="{pyb}" class="granica"/>')
    for i in range(3):
        s.append(f'<text x="{px0 + (i + 0.5) * okno:.0f}" y="{pyb + 32}" class="os-x">5 h</text>')
    # okno 1: szybkie zużycie do sufitu, potem czekanie; okno 2: wolniej, nie dochodzi; okno 3: puste
    a = px0 + 0.55 * okno
    s.append(f'<path d="M{px0},{pyb} L{a:.0f},{pyt} H{px0 + okno:.0f}" class="zuzycie"/>')
    s.append(f'<path d="M{px0 + okno:.0f},{pyb} L{px0 + 1.9 * okno:.0f},{pyb - 0.55 * (pyb - pyt):.0f} '
             f'H{px0 + 2 * okno:.0f}" class="zuzycie"/>')
    s.append(f'<rect x="{a:.0f}" y="{pyt + 6}" width="{px0 + okno - a:.0f}" height="{pyb - pyt - 6}" class="czekanie"/>')
    s.append(f'<text x="{(a + px0 + okno) / 2:.0f}" y="{pyt + 50}" class="czekanie-napis">czeka</text>')
    s.append(f'<text x="{px0 - 20}" y="{pyb + 80}" class="przypis">do tego limit tygodniowy</text>')
    s.append(f'<line x1="{px0}" y1="{pyb}" x2="{px1}" y2="{pyb}" class="os"/>')
    # --- dół: proporcja w całej próbie ---
    yp, dl = 520, 900
    wcz, nap = LIMITY_PROBA["wczytane"], LIMITY_PROBA["napisane"]
    mln = lambda v: f"{v / 1e6:.1f}".replace(".", ",")
    s.append(f'<text x="0" y="{yp - 18}" class="pyta">cała próba demo ({LIMITY_PROBA["sesje"]} sesji)</text>')
    s.append(f'<rect x="150" y="{yp}" width="{dl}" height="18" rx="4" class="wzrost"/>')
    s.append(f'<text x="0" y="{yp + 17}" class="etykieta">wczytane</text>')
    s.append(f'<text x="{150 + dl + 12}" y="{yp + 17}" class="wartosc">{mln(wcz)} mln</text>')
    s.append(f'<rect x="150" y="{yp + 26}" width="{max(dl * nap / wcz, 4):.1f}" height="18" rx="4" class="napisane"/>')
    s.append(f'<text x="0" y="{yp + 43}" class="etykieta">napisane</text>')
    s.append(f'<text x="{150 + dl * nap / wcz + 12:.0f}" y="{yp + 43}" class="wartosc">{mln(nap)} mln</text>')
    s.append("</svg>")
    zapisz_figure("_limity.md", "\n".join(s))
    print(f"limity: sesja {n} kroków, {suma} wczytane; próba {wcz}/{nap} -> figury/_limity.md")


def demo_architektura():
    """Architektura demo: run.sh (program) uruchamia sesje modeli (planista, trzech wykonawców,
    redaktor) i programy (konstrukcja bazowa, verify.py); jedyną pamięcią między sesjami są pliki.
    Liczby z demo-automorfizmy/konfiguracja.env (55 min, planista 4, wykonawcy 12, do 3 równolegle)."""
    W, H = 1180, 540
    G, P = "#1f4e79", "#a65a17"
    s = [f'<svg viewBox="0 0 {W} {H}" class="architektura" role="img" aria-label="Architektura demo: skrypt '
         'run.sh pilnuje czasu i uruchamia kolejno: etap 0 (program), w pętli planistę (model), trzech '
         'wykonawców równolegle (modele) i weryfikator (program), na koniec redaktora (model); wszyscy '
         'czytają i piszą wspólne pliki w repozytorium">',
         '<defs><marker id="ar-grot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
         'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>']
    # pas zarządcy
    s.append(f'<rect x="0" y="0" width="{W}" height="54" rx="8" class="zarzadca"/>')
    s.append(f'<text x="{W / 2}" y="36" class="zarzadca-napis"><tspan class="mocny">run.sh</tspan>: '
             'zegar 55 min · uruchamia · weryfikuje · commit i push</text>')
    yb, hb = 190, 150              # górna krawędź i wysokość rzędu ról
    yp = 420                       # pas plików
    def model(x, w, linie, y=yb, h=hb):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{P}"/>')
        for k, (t, kl) in enumerate(linie):
            s.append(f'<text x="{x + w / 2}" y="{y + h / 2 - (len(linie) - 1) * 16 + k * 32 + 9:.0f}" class="{kl} bialy">{t}</text>')
    def program(x, w, linie):
        s.append(f'<rect x="{x}" y="{yb}" width="{w}" height="{hb}" rx="8" fill="#fff" stroke="{G}" stroke-width="3"/>')
        for k, (t, kl) in enumerate(linie):
            s.append(f'<text x="{x + w / 2}" y="{yb + hb / 2 - (len(linie) - 1) * 16 + k * 32 + 9:.0f}" class="{kl} granat">{t}</text>')
    def strz(x1, x2, y=yb + hb / 2):
        s.append(f'<line x1="{x1}" y1="{y}" x2="{x2 - 4}" y2="{y}" class="strz" marker-end="url(#ar-grot)"/>')
    def pliki(xc):   # strzałka w obie strony między rolą a pasem plików
        s.append(f'<line x1="{xc}" y1="{yb + hb + 6}" x2="{xc}" y2="{yp - 6}" class="strz-pliki" '
                 'marker-start="url(#ar-grot)" marker-end="url(#ar-grot)"/>')
    # etap 0
    program(0, 140, [("etap 0", "rola"), ("program", "maly"), ("stopień 25", "maly")])
    strz(140, 200); pliki(70)
    # planista
    model(200, 180, [("planista", "rola"), ("model · 4 min", "maly"), ("≤ 3 zadania", "maly")])
    strz(380, 440); pliki(290)
    # trzej wykonawcy
    s.append('<text x="550" y="176" class="maly szary">równolegle, 12 min</text>')
    for k in range(3):
        model(440, 220, [("wykonawca · Sage", "rola-mala")], y=yb + k * 52, h=46)
    strz(660, 720); pliki(550)
    # weryfikator
    program(720, 180, [("verify.py", "rola"), ("program", "maly"), ("dokładnie nad Q", "maly")])
    pliki(810)
    # pętla: z weryfikatora z powrotem do planisty
    s.append(f'<path d="M810,{yb - 4} V110 H290 V{yb - 6}" fill="none" class="strz" marker-end="url(#ar-grot)"/>')
    s.append('<text x="550" y="100" class="maly szary">kolejna iteracja, póki jest czas</text>')
    # redaktor
    strz(900, 970)
    model(970, 210, [("redaktor", "rola"), ("model · na koniec", "maly"), ("raport PDF", "maly")])
    pliki(1075)
    # pas plików
    s.append(f'<rect x="0" y="{yp}" width="{W}" height="64" rx="8" class="pliki"/>')
    s.append(f'<text x="{W / 2}" y="{yp + 41}" class="pliki-napis"><tspan class="mocny">pliki w repozytorium:</tspan> '
             'dziennik · plan · zadania · notatki · wyniki zweryfikowane · raport</text>')
    s.append(f'<rect x="0" y="{H - 30}" width="26" height="22" rx="4" fill="{P}"/>')
    s.append(f'<text x="36" y="{H - 10}" class="legenda">model: osobna sesja, start od pustego kontekstu</text>')
    s.append(f'<rect x="640" y="{H - 30}" width="26" height="22" rx="4" fill="#fff" stroke="{G}" stroke-width="3"/>')
    s.append(f'<text x="676" y="{H - 10}" class="legenda">program</text>')
    s.append("</svg>")
    zapisz_figure("_demo-architektura.md", "\n".join(s))
    print("demo: architektura -> figury/_demo-architektura.md")


def software_12():
    """Software 1.0 i 2.0 (Karpathy 2017): przykłady programów pisanych i zapis uczenia modelu."""
    s = ['<div class="software-12">',
         '<div class="kol s1"><div class="tor">SOFTWARE 1.0</div>',
         '<div class="pyta">program to tekst w języku formalnym</div>',
         '<ul class="przyklady">', *(f"<li>{t}</li>" for t in SOFTWARE_1), '</ul>',
         '<div class="werdykt">każdy krok wynika z kodu;<br>błąd ma swoją linię</div></div>',
         '<div class="kol s2"><div class="tor">SOFTWARE 2.0</div>',
         '<div class="pyta">program to wagi θ, dobrane optymalizacją</div>',
         '<div class="wzory">',
         '<div><i>f</i><sub><i>θ</i></sub> : <i>X</i> → <i>Y</i>,&ensp;<i>θ</i> ∈ ℝ<sup><i>N</i></sup></div>',
         '<div><i>L</i>(<i>θ</i>) = Σ<sub><i>i</i></sub> <i>ℓ</i>(<i>f</i><sub><i>θ</i></sub>(<i>x<sub>i</sub></i>), <i>y<sub>i</sub></i>) → min</div>',
         '<div><i>θ</i> ← <i>θ</i> − <i>η</i> ∇<i>L</i>(<i>θ</i>)</div>',
         '</div>',
         '<div class="skala"><i>N</i>: LeNet-5 ≈ 6·10<sup>4</sup>, otwarte LLM 10<sup>11</sup>–10<sup>12</sup></div>',
         '<div class="werdykt">pojedyncza waga nic nie znaczy;<br>działanie znamy z pomiaru</div></div>',
         '</div>']
    zapisz_figure("_software-12.md", "\n".join(s))
    print("software 1.0 i 2.0 -> figury/_software-12.md")


SOFTWARE_1 = ["aplikacje, przeglądarki", "systemy operacyjne", "interpretery i kompilatory", "TeX",
              "Sage, Singular"]


def tysiace(n):
    return f"{n:,}".replace(",", "\u202f")


def pewnosc(p):
    """Procent obcięty (nie zaokrąglony) do 0,1, żeby 0,99996 nie udawało 100%."""
    return f"{math.floor(p * 1000) / 10:.1f}".replace(".", ",") + "%"


def lenet_dane():
    opis = json.loads((KATALOG / "narzedzia" / "lenet.json").read_text(encoding="utf-8"))
    png = lambda nazwa: base64.b64encode((KATALOG / "img" / nazwa).read_bytes()).decode()
    return opis, png


def liczba_pl(v, miejsca=2):
    """Liczba z przecinkiem i prawdziwym minusem."""
    if abs(v) < 0.5 * 10 ** -miejsca:     # bez „−0,0”
        v = 0.0
    return f"{v:.{miejsca}f}".replace(".", ",").replace("-", "−")


def mlp_sinus():
    """Mała sieć 1 → 4 → 1 (ReLU) dopasowana do sin 2πx: graf z prawdziwymi wagami, wykres z danymi,
    wynikiem i czterema składnikami v_i·ReLU(w_i x + b_i) (kolor neuronu = kolor składnika).
    Dane: narzedzia/trenuj_mlp.py -> narzedzia/mlp.json."""
    m = json.loads((KATALOG / "narzedzia" / "mlp.json").read_text(encoding="utf-8"))
    W, H = 1180, 560
    kolory = ["#1f4e79", "#59a14f", "#b07aa1", "#9c755f"]
    n = m["ukryte"]
    # graf: każdy parametr to krawędź; wyrazy wolne jako krawędzie z węzłów stałej 1 (u góry warstwy)
    xw, xu, xy = 50, 250, 440
    yu = [145 + 85 * i for i in range(n)]              # neurony ukryte
    yx, y1w, y1u, yf = 290, 170, 60, 250               # x, 1 przy wejściu, 1 przy warstwie ukrytej, f
    r = 22
    s = [f'<svg viewBox="0 0 {W} {H}" class="lenet" role="img" aria-label="Sieć z jednym wejściem, {n} '
         f'neuronami ukrytymi i jednym wyjściem, dopasowana do sin 2 pi x na odcinku od 0 do 1; w grafie '
         f'wyrazy wolne to krawędzie z węzłów stałej 1, razem {m["parametry"]} krawędzi; wynik jest '
         f'funkcją łamaną, sumą {n} składników, każdy zaczyna się załamaniem w innym punkcie">',
         f'<text x="0" y="28" class="pyta">{m["punkty"]} punktów z sin 2πx · sieć 1 → {n} → 1 · '
         f'każda krawędź to jedna waga ({m["parametry"]} krawędzi)</text>']
    for i in range(n):
        for y_ in (yx, y1w):
            s.append(f'<line x1="{xw}" y1="{y_}" x2="{xu}" y2="{yu[i]}" class="mlp-kraw"/>')
    for y_ in yu + [y1u]:
        s.append(f'<line x1="{xu}" y1="{y_}" x2="{xy}" y2="{yf}" class="mlp-kraw"/>')
    for xc, yc_ in ((xw, y1w), (xu, y1u)):
        s.append(f'<circle cx="{xc}" cy="{yc_}" r="{r}" class="wezel wezel-jeden"/>')
        s.append(f'<text x="{xc}" y="{yc_ + 9}" class="jeden">1</text>')
    s.append(f'<circle cx="{xw}" cy="{yx}" r="{r}" class="wezel"/>')
    s.append(f'<text x="{xw}" y="{yx + 9}" class="zmienna" text-anchor="middle">x</text>')
    s.append(f'<circle cx="{xy}" cy="{yf}" r="{r}" class="wezel"/>')
    s.append(f'<text x="{xy}" y="{yf + 9}" class="zmienna" text-anchor="middle">f</text>')
    for i in range(n):
        s.append(f'<circle cx="{xu}" cy="{yu[i]}" r="{r}" class="wezel" style="stroke:{kolory[i]};stroke-width:4"/>')
    # wzór pod grafem
    it = lambda z: f'<tspan font-style="italic">{z}</tspan>'
    s.append(f'<text x="0" y="490" class="wzor">{it("f")}({it("x")}) = Σ{it("ᵢ")} {it("vᵢ")} · '
             f'max({it("wᵢ x")} + {it("bᵢ")}, 0) + {it("c")}</text>')
    # wykres
    px0, px1, py0, py1, ymax = 590, 1160, 60, 420, 1.45
    X = lambda v: px0 + v * (px1 - px0)
    Y = lambda v: (py0 + py1) / 2 - v / ymax * (py1 - py0) / 2
    s.append(f'<line x1="{px0}" y1="{Y(0):.1f}" x2="{px1}" y2="{Y(0):.1f}" class="os"/>')
    s.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" class="os"/>')
    s.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" class="os"/>')
    s.append(f'<defs><clipPath id="mlp-ramka"><rect x="{px0}" y="{py0}" width="{px1 - px0}" '
             f'height="{py1 - py0}"/></clipPath></defs>')
    for v in (-1, 1):
        s.append(f'<line x1="{px0 - 6}" y1="{Y(v):.1f}" x2="{px0}" y2="{Y(v):.1f}" class="os"/>')
        s.append(f'<text x="{px0 - 12}" y="{Y(v) + 8:.1f}" class="mlp-podzialka" text-anchor="end">'
                 f'{liczba_pl(v, 0)}</text>')
    for v in (0.5, 1):                       # podpisy osi x pod wykresem, bo przy osi zasłania je krzywa
        s.append(f'<line x1="{X(v):.1f}" y1="{Y(0) - 6:.1f}" x2="{X(v):.1f}" y2="{Y(0) + 6:.1f}" class="os"/>')
        s.append(f'<line x1="{X(v):.1f}" y1="{py1}" x2="{X(v):.1f}" y2="{py1 + 6}" class="os"/>')
        s.append(f'<text x="{X(v):.1f}" y="{py1 + 30}" class="mlp-podzialka" text-anchor="middle">'
                 f'{liczba_pl(v, 1 if v < 1 else 0)}</text>')
    s.append(f'<text x="{px0}" y="{py1 + 30}" class="mlp-podzialka" text-anchor="middle">0</text>')
    linia = lambda ys: " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(m["siatka"], ys))
    for i, sk in enumerate(m["skladniki"]):   # wychodzą poza ±ymax: przycięte ramką, nie spłaszczone
        s.append(f'<polyline points="{linia(sk)}" class="mlp-skladnik" clip-path="url(#mlp-ramka)" '
                 f'style="stroke:{kolory[i]}"/>')
    s.append(f'<polyline points="{linia(m["f"])}" class="mlp-f"/>')
    for a, b in zip(m["x"], m["y"]):
        s.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="5" class="mlp-punkt"/>')
    s.append(f'<text x="{px0}" y="490" class="mlp-legenda">kolory: {n} neurony · '
             '<tspan class="mlp-legenda-f">pomarańcz: suma f</tspan> · kropki: dane</text>')
    s.append(f'<text x="0" y="{H - 14}" class="podsumowanie">{m["parametry"]} liczb dobrał spadek gradientu '
             f'({tysiace(m["kroki"])} kroków); LeNet-5 ma ich {tysiace(lenet_dane()[0]["parametry"])}, duże modele 10<tspan '
             'baseline-shift="super" font-size="70%">11</tspan>–10<tspan baseline-shift="super" '
             'font-size="70%">12</tspan></text>')
    s.append("</svg>")
    zapisz_figure("_mlp-sinus.md", "\n".join(s))
    print(f"MLP 1→{n}→1: MSE {m['strata']} -> figury/_mlp-sinus.md")


def lenet_droga():
    """LeNet-5, slajd przed wagami: co wychodzi z każdego etapu dla pierwszej cyfry testowej,
    mapy w jednej skali (widać, jak obraz maleje), na końcu pewność dla każdej cyfry.
    Na to graf połączeń: w części pełnej blade krawędzie „każdy z każdym”, pomarańczowe = największe
    wkłady waga × wartość od wygranej cyfry wstecz (grubość ~ wkład); w części splotowej okna, od których
    zależy jedna liczba (5×5 splotu, 2×2 maksimum), aż do okna na obrazie.
    Dane: narzedzia/trenuj_lenet.py (droga_cyfry, sciezka_cyfry)."""
    opis, png = lenet_dane()
    d = opis["droga"]
    k = d["ksztalty"]
    sc = d["sciezka"]
    W, H = 1180, 630
    yc, yd = 250, 470          # środek kolumn, pierwsza linia podpisu
    s_map, s_wej = 2, 4         # piksel mapy → piksele rysunku
    pr = d["pewnosci"]
    wygrana = max(range(10), key=lambda i: pr[i])
    wiersz, pasek = 36, 90     # wynik: skok wiersza, długość paska przy 100%

    def wymiary(nazwa):
        if nazwa == "wejscie":
            return 28 * s_wej, 28 * s_wej
        if len(k[nazwa]) == 3:
            c, h, w = k[nazwa]
            return w * s_map, ((c - 1) * d["skok"][nazwa] + h) * s_map
        n = k[nazwa][0]
        return 14, n * jednostka(n)

    jednostka = lambda n: 3 if n > 100 else 4     # wysokość jednej liczby w pasku wektora

    kolumny = ["wejscie", "splot1", "pool1", "splot2", "pool2", "pelna1", "pelna2"]
    podpis = {"wejscie": ("obraz", "28×28"), "splot1": ("6 map", "28×28"), "pool1": ("6 map", "14×14"),
              "splot2": ("16 map", "10×10"), "pool2": ("16 map", "5×5"), "pelna1": ("120", "liczb"),
              "pelna2": ("84", "liczby")}
    operacja = [("splot", "5×5"), ("max", "2×2"), ("splot", "5×5"), ("max", "2×2"), ("pełna", ""),
                ("pełna", ""), ("pełna", "")]
    szer = [wymiary(n)[0] for n in kolumny] + [215]
    odstep = (W - sum(szer)) / len(operacja)
    # położenie kolumn: lewy brzeg, góra
    poz, x = {}, 0
    for i, nazwa in enumerate(kolumny):
        w, h = wymiary(nazwa)
        if nazwa in ("pool1", "pool2"):      # wiersze map jak w kolumnie przed poolingiem
            gora = yc - wymiary(kolumny[i - 1])[1] / 2 + (wymiary(kolumny[i - 1])[0] - w) / 2
        else:
            gora = yc - h / 2
        poz[nazwa] = (x, gora)
        x += w + odstep
    x_wyn = x
    y0 = yc - 10 * wiersz / 2

    def piksel(nazwa, c, r, s):
        """Środek piksela (r, s) mapy c; dla obrazu c ignorowane."""
        x, g = poz[nazwa]
        if nazwa == "wejscie":
            return x + (s + 0.5) * s_wej, g + (r + 0.5) * s_wej
        return x + (s + 0.5) * s_map, g + (c * d["skok"][nazwa] + r + 0.5) * s_map

    def okno(nazwa, c, r, s, bok, klasa="okno"):
        """Ramka wokół kwadratu bok×bok pikseli o lewym górnym rogu (r, s)."""
        sk = s_wej if nazwa == "wejscie" else s_map
        px, py = piksel(nazwa, c, r, s)
        x0, y0_ = px - sk / 2, py - sk / 2
        return (f'<rect x="{x0 - 1:.1f}" y="{y0_ - 1:.1f}" width="{bok * sk + 2}" height="{bok * sk + 2}" '
                f'class="{klasa}"/>'), (x0 + bok * sk + 1, y0_ - 1, y0_ + bok * sk + 1)

    def liczba(nazwa, j, strona):        # punkt na lewym (strona=0) lub prawym brzegu paska wektora
        x, g = poz[nazwa]
        return x + strona * 14, g + (j + 0.5) * jednostka(k[nazwa][0])

    def wynik(c):
        return x_wyn - 2, y0 + c * wiersz + 18

    def kraw(p, q, grub, klasa="kraw"):
        return (f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" class="{klasa}" '
                f'stroke-width="{grub:.2f}"/>')

    s = [f'<svg viewBox="0 0 {W} {H}" class="lenet" role="img" aria-label="Droga cyfry {d["prawda"]} przez sieć '
         'LeNet-5: obraz 28 na 28, 6 map po pierwszym splocie, zmniejszone o połowę po max-poolingu, 16 map '
         'po drugim splocie i znów o połowę, potem 120, 84 i 10 liczb; na końcu pewność dla każdej cyfry. '
         'Krawędzie: w części pełnej każda liczba łączy się z każdą; pomarańczowe krawędzie to największe '
         'wkłady do odpowiedzi, cofając się aż do okna 5 na 5 pikseli na górnej kresce siódemki">',
         '<text x="0" y="30" class="pyta">pierwsza cyfra testowa w drodze przez sieć · '
         'ciemniej = większa wartość · szare krawędzie: każda z każdą</text>']

    # tło: „każdy z każdym” w części pełnej, na próbce punktów
    def probka(nazwa, n, strona):
        return [liczba(nazwa, round((i + 0.5) * k[nazwa][0] / n - 0.5), strona) for i in range(n)]
    xp2, _ = poz["pool2"]
    zrodla = [(xp2 + 5 * s_map, piksel("pool2", c, 2, 0)[1]) for c in range(16)]
    for a_, b_ in [(zrodla, probka("pelna1", 12, 0)), (probka("pelna1", 12, 1), probka("pelna2", 12, 0)),
                   (probka("pelna2", 12, 1), [wynik(c) for c in range(10)])]:
        s += [kraw(p, q, 0.8, "kraw-tlo") for p in a_ for q in b_]

    # kolumny: obrazy, ramki, podpisy; nazwa operacji niżej, pod odstępem (inaczej zlewa się z podpisami)
    for i, nazwa in enumerate(kolumny):
        w, h = wymiary(nazwa)
        x, gora = poz[nazwa]
        s.append(f'<image x="{x:.0f}" y="{gora:.0f}" width="{w}" height="{h}" preserveAspectRatio="none" '
                 f'class="piksele" href="data:image/png;base64,{png(d["pliki"][nazwa])}"/>')
        # ramki, bo zera są białe jak tło: wokół każdej mapy, wokół całego wektora
        if nazwa == "wejscie":
            ramki = []
        elif len(k[nazwa]) == 3:
            c, hm, _ = k[nazwa]
            ramki = [(gora + m * d["skok"][nazwa] * s_map, hm * s_map) for m in range(c)]
        else:
            ramki = [(gora, h)]
        for yr, hr in ramki:
            s.append(f'<rect x="{x - 0.5:.1f}" y="{yr - 0.5:.1f}" width="{w + 1}" height="{hr + 1}" class="ramka"/>')
        for j, t in enumerate(podpis[nazwa]):
            s.append(f'<text x="{x + w / 2:.0f}" y="{yd + 28 * j}" class="warstwa">{t}</text>')
        for j, t in enumerate(t for t in operacja[i] if t):
            s.append(f'<text x="{x + w + odstep / 2:.0f}" y="{yd + 64 + 28 * j}" class="pooling">{t}</text>')

    # wynik: dziesięć wierszy cyfra + pasek pewności
    for c in range(10):
        y = y0 + c * wiersz
        mocny = " mocny" if c == wygrana else ""
        s.append(f'<text x="{x_wyn + 10:.0f}" y="{y + 26:.0f}" class="cyfra-wynik{mocny}">{c}</text>')
        s.append(f'<rect x="{x_wyn + 32:.0f}" y="{y + 7:.0f}" width="{pasek}" height="22" class="tor"/>')
        s.append(f'<rect x="{x_wyn + 32:.0f}" y="{y + 7:.0f}" width="{pr[c] * pasek:.1f}" height="22" '
                 f'class="pasek{mocny}"/>')
        if c == wygrana:
            s.append(f'<text x="{x_wyn + 32 + pasek + 8:.0f}" y="{y + 26:.0f}" class="pewnosc-wynik">'
                     f'{pewnosc(pr[c])}</text>')
    for j, t in enumerate(("10 cyfr:", "pewność")):
        s.append(f'<text x="{x_wyn + 80:.0f}" y="{yd + 28 * j}" class="warstwa">{t}</text>')

    # ścieżka w części pełnej: grubość ~ wkład, osobno w każdym etapie
    grub = lambda v, m: 1.2 + 4 * v / m
    m84 = max(e["wklad"] for e in sc["do84"])
    m120 = max(e["wklad"] for e in sc["do120"])
    m400 = max(e["wklad"] for e in sc["do400"])
    s += [kraw(liczba("pelna2", e["j"], 1), wynik(sc["cel"]), grub(e["wklad"], m84)) for e in sc["do84"]]
    s += [kraw(liczba("pelna1", e["j"], 1), liczba("pelna2", e["do"], 0), grub(e["wklad"], m120))
          for e in sc["do120"]]
    do400 = {(tuple(e["piksel"]), e["do"]): e["wklad"] for e in sc["do400"]}    # bez powtórzeń
    s += [kraw(piksel("pool2", *p), liczba("pelna1", j, 0), grub(v, m400)) for (p, j), v in do400.items()]
    for nazwa, js in [("pelna2", {e["j"] for e in sc["do84"]}), ("pelna1", {e["j"] for e in sc["do120"]})]:
        x, g = poz[nazwa]
        u = jednostka(k[nazwa][0])
        s += [f'<rect x="{x - 2}" y="{g + j * u - 1:.1f}" width="18" height="{u + 2}" class="okno"/>'
              for j in sorted(js)]
    for p in {p for p, _ in do400}:
        s.append(okno("pool2", *p, 1)[0])

    # część splotowa: jedna liczba i okna, od których zależy
    c2, r2, s2 = sc["splot2"]
    s.append(okno("splot2", c2, 2 * (r2 // 2), 2 * (s2 // 2), 2)[0])          # okno maksimum 2×2
    s.append(kraw(piksel("splot2", *sc["splot2"]), piksel("pool2", *sc["pool2"]), 2.5))
    r0, q0 = sc["okno_pool1"]
    mk = max(sc["wklady_kanalow"])
    for c in range(6):                                                           # okno splotu: 6 map × 5×5
        ramka, (xr, yg, yd_) = okno("pool1", c, r0, q0, 5)
        s.append(ramka)
        g = 0.6 + 1.6 * sc["wklady_kanalow"][c] / mk
        cel = piksel("splot2", *sc["splot2"])
        s += [kraw((xr, yg), cel, g, "kraw-stozek"), kraw((xr, yd_), cel, g, "kraw-stozek")]
    s.append(kraw(piksel("pool1", *sc["pool1"]), piksel("splot2", *sc["splot2"]), 2.5))
    c1, r1, s1 = sc["splot1"]
    s.append(okno("splot1", c1, 2 * (r1 // 2), 2 * (s1 // 2), 2)[0])
    s.append(kraw(piksel("splot1", *sc["splot1"]), piksel("pool1", *sc["pool1"]), 2.5))
    ramka, (xr, yg, yd_) = okno("wejscie", 0, *sc["okno_wejscia"], 5, "okno okno-mocne")
    s.append(ramka)
    cel = piksel("splot1", *sc["splot1"])
    s += [kraw((xr, yg), cel, 1.5, "kraw-stozek"), kraw((xr, yd_), cel, 1.5, "kraw-stozek")]

    s.append(f'<text x="0" y="{H - 14}" class="podsumowanie">pomarańcz: największe wkłady waga × wartość, '
             f'od odpowiedzi {sc["cel"]} wstecz; ramki: okna 5×5 i 2×2</text>')
    s.append("</svg>")
    zapisz_figure("_lenet-droga.md", "\n".join(s))
    print(f"LeNet-5: droga cyfry {d['prawda']} -> {wygrana} ({pewnosc(pr[wygrana])}) -> figury/_lenet-droga.md")


def lenet_wagi():
    """LeNet-5, slajd 1: architektura jako ciąg bloków, pod każdą warstwą z wagami jej wagi
    (piksel = waga) i ich liczba. Dane: narzedzia/trenuj_lenet.py."""
    opis, png = lenet_dane()
    W, H = 1180, 400
    skale = [4, 1.6, 0.6, 0.9, 1.2]
    rodzaj = ["splot", "splot", "pełna", "pełna", "pełna"]
    wymiar = ["6 × 5×5", "16 × 6×5×5", "400 → 120", "120 → 84", "84 → 10"]
    obrazy = [(w * k, h * k) for (w, h), k in zip(opis["warstwy_png"], skale)]
    # kolumny: wejście, pięć warstw, wyjście; szerokość = max(obraz, napis)
    napis = [70, 100, 145, 120, 110, 95]
    szer = [70] + [max(w, n) for (w, _), n in zip(obrazy, napis[1:])] + [90]
    # odstępy: po splotach jest max-pooling (2×2), więc szerszy odstęp z podpisem
    pooling = [False, True, True, False, False, False]
    jednostka = (W - sum(szer)) / sum(1.6 if p else 1 for p in pooling)
    odstepy = [jednostka * (1.6 if p else 1) for p in pooling]
    yb, hb, yw, yl = 70, 84, 255, 330     # góra bloków, wysokość bloku, środek wag, liczba wag
    s = [f'<svg viewBox="0 0 {W} {H}" class="lenet" role="img" aria-label="Architektura sieci LeNet-5: '
         'obraz 28 na 28, dwie warstwy splotowe z max-poolingiem, trzy warstwy pełne, 10 wyjść; pod każdą '
         'warstwą jej wagi i ich liczba">',
         '<defs><marker id="lenet-grot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
         'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>',
         '<text x="0" y="30" class="pyta">bloki: warstwy sieci · pod spodem: piksel = jedna waga '
         '(pomarańcz dodatnia, szarość ujemna)</text>']
    x = 0
    for k, w in enumerate(szer):
        sx = x + w / 2
        if k == 0:
            bok = 70
            s.append(f'<image x="{x:.0f}" y="{yb + (hb - bok) / 2:.0f}" width="{bok}" height="{bok}" class="piksele" '
                     f'href="data:image/png;base64,{png(opis["testowe"][0]["plik"])}"/>')
            s.append(f'<text x="{sx:.0f}" y="{yb + hb + 34}" class="warstwa">28×28</text>')
        elif k == len(szer) - 1:
            s.append(f'<rect x="{x:.0f}" y="{yb}" width="{w:.0f}" height="{hb}" rx="8" class="blok-wyjscie"/>')
            s.append(f'<text x="{sx:.0f}" y="{yb + 36}" class="warstwa">cyfra</text>')
            s.append(f'<text x="{sx:.0f}" y="{yb + 66}" class="warstwa">0–9</text>')
        else:
            i = k - 1
            ow, oh = obrazy[i]
            s.append(f'<rect x="{x:.0f}" y="{yb}" width="{w:.0f}" height="{hb}" rx="8" class="blok"/>')
            s.append(f'<text x="{sx:.0f}" y="{yb + 36}" class="warstwa">{rodzaj[i]}</text>')
            s.append(f'<text x="{sx:.0f}" y="{yb + 66}" class="warstwa">{wymiar[i]}</text>')
            s.append(f'<line x1="{sx:.0f}" y1="{yb + hb}" x2="{sx:.0f}" y2="{yw - oh / 2 - 8:.0f}" class="lacznik"/>')
            s.append(f'<image x="{sx - ow / 2:.0f}" y="{yw - oh / 2:.0f}" width="{ow:.0f}" height="{oh:.0f}" '
                     f'class="piksele" href="data:image/png;base64,{png(f"lenet-warstwa-{i + 1}.png")}"/>')
            s.append(f'<text x="{sx:.0f}" y="{yl}" class="liczba">{tysiace(opis["parametry_warstw"][i])} wag</text>')
        if k < len(odstepy):
            x0, x1, ya = x + w + 6, x + w + odstepy[k] - 6, yb + hb / 2
            s.append(f'<line x1="{x0:.0f}" y1="{ya:.0f}" x2="{x1:.0f}" y2="{ya:.0f}" class="strzalka-linia" '
                     'marker-end="url(#lenet-grot)"/>')
            if pooling[k]:
                xm = (x0 + x1) / 2
                s.append(f'<text x="{xm:.0f}" y="{yb + hb + 34}" class="pooling">max</text>')
                s.append(f'<text x="{xm:.0f}" y="{yb + hb + 62}" class="pooling">2×2</text>')
        x += w + (odstepy[k] if k < len(odstepy) else 0)
    s.append(f'<text x="0" y="{H - 14}" class="podsumowanie">razem {tysiace(opis["parametry"])} wag; '
             f'wszystkie ustawił trening na {tysiace(opis["obrazy_uczace"])} cyfrach ({opis["epoki"]} epok)</text>')
    s.append("</svg>")
    zapisz_figure("_lenet-wagi.md", "\n".join(s))
    print(f"LeNet-5: {opis['parametry']} wag -> figury/_lenet-wagi.md")


def lenet_odpowiedzi():
    """LeNet-5, slajd 2: odpowiedzi na pierwsze cyfry zbioru testowego (bez wybierania),
    najpewniejsze błędy i histogram pewności przy wszystkich błędach. Dane: narzedzia/trenuj_lenet.py."""
    opis, png = lenet_dane()
    W, H = 1180, 600
    bok, yd = 70, 44
    s = [f'<svg viewBox="0 0 {W} {H}" class="lenet" role="img" aria-label="Odpowiedzi sieci LeNet-5 na pierwsze '
         'cyfry zbioru testowego, jej najpewniejsze błędy i histogram pewności przy wszystkich błędach">',
         f'<text x="0" y="{yd - 16}" class="pyta">pierwsze cyfry testowe: odpowiedź i pewność</text>']
    for k, c in enumerate(opis["testowe"]):
        x = k * (bok + 18)
        s.append(f'<image x="{x}" y="{yd}" width="{bok}" height="{bok}" class="piksele" '
                 f'href="data:image/png;base64,{png(c["plik"])}"/>')
        klasa = "odp" if c["odpowiedz"] == c["prawda"] else "odp zla"
        s.append(f'<text x="{x + bok / 2}" y="{yd + bok + 32}" class="{klasa}">{c["odpowiedz"]}</text>')
        s.append(f'<text x="{x + bok / 2}" y="{yd + bok + 60}" class="pewnosc">{pewnosc(c["pewnosc"])}</text>')
    xb = 770
    s.append(f'<text x="{xb}" y="{yd - 16}" class="pyta">najpewniejsze z {opis["bledy_liczba"]} błędów</text>')
    for k, c in enumerate(opis["bledy_najpewniejsze"]):
        x = xb + k * (bok + 30)
        s.append(f'<image x="{x}" y="{yd}" width="{bok}" height="{bok}" class="piksele" '
                 f'href="data:image/png;base64,{png(c["plik"])}"/>')
        s.append(f'<text x="{x + bok / 2}" y="{yd + bok + 32}" class="odp zla">{c["odpowiedz"]}</text>')
        s.append(f'<text x="{x + bok / 2}" y="{yd + bok + 60}" class="pewnosc">{pewnosc(c["pewnosc"])}</text>')
        s.append(f'<text x="{x + bok / 2}" y="{yd + bok + 88}" class="prawda">jest {c["prawda"]}</text>')
    # histogram: przedziały 10 pkt proc. od 10% (pewność wybranej z 10 cyfr nie spada poniżej 10%)
    kosze = [0] * 9
    for p in opis["bledy_pewnosci"]:
        kosze[min(int(p * 10), 9) - 1] += 1
    yt, y0, y1 = 262, 300, 516          # tytuł, góra i dół obszaru słupków
    x0, x1 = 0, 900
    kw = (x1 - x0) / len(kosze)
    skala = (y1 - y0 - 34) / max(kosze)
    s.append(f'<text x="0" y="{yt}" class="pyta">pewność sieci przy każdym z {opis["bledy_liczba"]} błędów '
             '(liczba błędów w przedziale)</text>')
    s.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" class="os"/>')
    for k, n in enumerate(kosze):
        bx, bw = x0 + k * kw + 0.18 * kw, 0.64 * kw
        h = n * skala
        if n:
            r = min(4, h)
            klasa = "slupek mocny" if k == len(kosze) - 1 else "slupek"
            s.append(f'<path d="M{bx:.1f},{y1} V{y1 - h + r:.1f} Q{bx:.1f},{y1 - h:.1f} {bx + r:.1f},{y1 - h:.1f} '
                     f'H{bx + bw - r:.1f} Q{bx + bw:.1f},{y1 - h:.1f} {bx + bw:.1f},{y1 - h + r:.1f} V{y1} Z" '
                     f'class="{klasa}"/>')
        s.append(f'<text x="{bx + bw / 2:.0f}" y="{y1 - h - 10:.0f}" class="ile">{n}</text>')
        s.append(f'<text x="{bx + bw / 2:.0f}" y="{y1 + 32}" class="przedzial">{(k + 1) * 10}–{(k + 2) * 10}%</text>')
    s.append(f'<text x="{x1 + 30}" y="{y0 + 40}" class="przypis-mocny">{kosze[-1]} błędów z pewnością</text>')
    s.append(f'<text x="{x1 + 30}" y="{y0 + 70}" class="przypis-mocny">ponad 90%,</text>')
    s.append(f'<text x="{x1 + 30}" y="{y0 + 100}" class="przypis-mocny">w tym {opis["bledy_pewnosc_ponad_99"]} '
             'ponad 99%</text>')
    s.append(f'<text x="{x1 + 30}" y="{y0 + 160}" class="przypis">„nie wiem”, czyli</text>')
    s.append(f'<text x="{x1 + 30}" y="{y0 + 190}" class="przypis">po 10% na cyfrę:</text>')
    s.append(f'<text x="{x1 + 30}" y="{y0 + 220}" class="przypis">ani razu</text>')
    proc = f'{opis["trafnosc_testowa"] * 100:.1f}'.replace(".", ",")
    s.append(f'<text x="0" y="{H - 8}" class="podsumowanie">trafia {proc}% z {tysiace(opis["obrazy_testowe"])} '
             f'nowych cyfr · zawsze wybiera którąś z 10</text>')
    s.append("</svg>")
    zapisz_figure("_lenet-odpowiedzi.md", "\n".join(s))
    print(f"LeNet-5: {proc}%, błędy wg pewności {kosze} -> figury/_lenet-odpowiedzi.md")

if __name__ == "__main__":
    FIGURY.mkdir(exist_ok=True)
    demo_zadanie()
    demo_architektura()
    software_12()
    mlp_sinus()
    lenet_droga()
    lenet_wagi()
    lenet_odpowiedzi()
    tokeny_slajdy()
    pretrening_rl()
    czat_agent()
    git_role()
    limity()
