"""Incorpora le figure PNG in base64 dentro presentazione_fonte.html
e produce presentazione.html, file unico autonomo (offline).

Uso:  python costruisci_presentazione.py
Da rilanciare dopo ogni modifica alla fonte o alle figure.
"""
import base64
import re
from pathlib import Path

FONTE = Path("presentazione_fonte.html")
FINALE = Path("presentazione.html")


def incorpora(match: re.Match) -> str:
    percorso = Path("figures") / match.group(1)
    dati = base64.b64encode(percorso.read_bytes()).decode("ascii")
    return f'src="data:image/png;base64,{dati}"'


html = FONTE.read_text(encoding="utf-8")
risultato, n = re.subn(r'src="figures/([^"]+)"', incorpora, html)
FINALE.write_text(risultato, encoding="utf-8")

print(f"Figure incorporate: {n}")
print(f"Scritto {FINALE} ({FINALE.stat().st_size / 1024 / 1024:.2f} MB)")
