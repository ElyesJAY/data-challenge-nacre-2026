"""Charte graphique de MEG APP et composants d'interface communs à toutes les pages."""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import streamlit as st

from app.lib.theme import ETATS, INK, MUTED, PRIMARY

IRISE = "linear-gradient(115deg, #dcf1f3 0%, #e7e3f8 34%, #fbe6ee 66%, #fdf2df 100%)"

CSS = f"""
<style>
:root {{ --ink:{INK}; --muted:{MUTED}; --primary:{PRIMARY}; --line:#e4e0ea; --irise:{IRISE}; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 5.5rem; }}
.meg-hero {{ display: grid; grid-template-columns: minmax(0, 1.75fr) minmax(0, 1fr); align-items: center; gap: 1.5rem;
  background: linear-gradient(115deg, #dcf1f3, #e7e3f8, #fbe6ee, #fdf2df, #dcf1f3); background-size: 300% 300%;
  animation: megIrise 18s ease-in-out infinite alternate; border-radius: 28px; padding: 2.4rem 2.6rem;
  border: 1px solid #ffffffc0; box-shadow: 0 22px 44px -30px #1b2b3a90, inset 0 1px 0 #ffffff; margin-bottom: 1.4rem; }}
@keyframes megIrise {{ 0% {{ background-position: 0% 50%; }} 100% {{ background-position: 100% 50%; }} }}
.meg-kicker {{ letter-spacing: .16em; text-transform: uppercase; font-size: .76rem; font-weight: 700; color: var(--primary); }}
.meg-hero .titre {{ font-family: "Source Serif Pro", Georgia, serif; font-size: 3.4rem; font-weight: 700; color: var(--ink);
  line-height: 1.05; margin: .4rem 0 .2rem; letter-spacing: .02em; }}
.meg-hero .accroche {{ font-family: "Source Serif Pro", Georgia, serif; font-style: italic; font-size: 1.45rem;
  color: var(--primary); margin-bottom: .8rem; }}
.meg-hero .texte {{ font-size: 1.1rem; color: #33475b; max-width: 640px; line-height: 1.6; }}
.meg-badges {{ display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1.2rem; }}
.meg-badge {{ background: #ffffffb3; border: 1px solid #ffffff; border-radius: 999px; padding: .38rem .9rem;
  font-size: .9rem; font-weight: 600; color: var(--ink); box-shadow: 0 4px 12px -8px #1b2b3a66; }}
.meg-art {{ position: relative; display: flex; justify-content: center; align-items: center; min-height: 230px; }}
.meg-art::before {{ content: ""; position: absolute; width: 250px; height: 250px; border-radius: 50%;
  background: radial-gradient(circle, #ffffffe6 0%, #ffffff00 68%); }}
.meg-art img {{ position: relative; width: 200px; filter: drop-shadow(0 20px 22px #1b2b3a38);
  animation: megFlotte 7s ease-in-out infinite; }}
@keyframes megFlotte {{ 50% {{ transform: translateY(-9px) rotate(-2deg); }} }}
.meg-perle {{ position: absolute; border-radius: 50%; background: radial-gradient(circle at 35% 30%, #ffffff, #efe7f7 60%, #d6c9e8);
  box-shadow: 0 6px 12px -6px #1b2b3a66; }}
@media (prefers-reduced-motion: reduce) {{ .meg-hero, .meg-art img {{ animation: none; }} }}
.meg-head {{ margin: .2rem 0 1rem; }}
.meg-head .titre {{ font-family: "Source Serif Pro", Georgia, serif; font-size: 2.2rem; font-weight: 700; color: var(--ink); }}
.meg-head .texte {{ font-size: 1.08rem; color: var(--muted); margin-top: .1rem; }}
.meg-head .trait {{ height: 4px; width: 72px; border-radius: 4px; background: var(--irise); margin-top: .7rem;
  box-shadow: 0 0 0 1px #e4e0ea; }}
.meg-card {{ background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 1.15rem 1.25rem;
  height: 100%; box-shadow: 0 6px 22px -18px #1b2b3a80; }}
.meg-card .ico {{ font-size: 1.55rem; line-height: 1; }}
.meg-card .t {{ font-weight: 700; color: var(--ink); margin: .55rem 0 .3rem; font-size: 1.04rem; }}
.meg-card .d {{ color: #46586a; font-size: .95rem; line-height: 1.5; }}
.meg-num {{ display: inline-flex; align-items: center; justify-content: center; width: 34px; height: 34px;
  border-radius: 50%; background: var(--irise); border: 1px solid #d9d3e4; font-weight: 700; color: var(--primary); }}
.meg-grid {{ display: grid; gap: .9rem; margin: .4rem 0 1.1rem; }}
.meg-steps {{ display: flex; gap: .5rem; flex-wrap: wrap; margin: -.2rem 0 1.3rem; }}
.meg-step {{ display: flex; align-items: center; gap: .5rem; padding: .38rem .9rem .38rem .45rem; border-radius: 999px;
  border: 1px solid var(--line); background: #fff; color: var(--muted); font-size: .9rem; font-weight: 600; }}
.meg-step .n {{ display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px;
  border-radius: 50%; background: #f1eff5; font-size: .8rem; }}
.meg-step.actif {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
.meg-step.actif .n {{ background: #ffffff33; color: #fff; }}
.meg-step.fait {{ color: var(--primary); }}
.meg-verdict {{ border-radius: 22px; padding: 1.5rem 1.7rem; margin-bottom: 1rem; border: 1px solid var(--c);
  border-left: 10px solid var(--c); background: linear-gradient(90deg, var(--fond), #ffffff 85%); }}
.meg-verdict .objet {{ color: var(--muted); font-size: .92rem; font-weight: 600; letter-spacing: .02em; }}
.meg-verdict .etat {{ font-family: "Source Serif Pro", Georgia, serif; font-size: 2rem; font-weight: 700; color: var(--ink);
  margin: .15rem 0 .35rem; }}
.meg-verdict .phrase {{ font-size: 1.12rem; color: #2c3e50; }}
.meg-niveau {{ background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.1rem; height: 100%; }}
.meg-niveau.off {{ background: #faf9fc; opacity: .8; }}
.meg-niveau .lv {{ text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; font-weight: 700; color: var(--muted); }}
.meg-niveau .pred {{ font-family: "Source Serif Pro", Georgia, serif; font-size: 1.5rem; font-weight: 700; color: var(--ink);
  margin: .2rem 0 .55rem; word-break: break-word; }}
.meg-bar {{ height: 8px; border-radius: 8px; background: #eeebf3; overflow: hidden; }}
.meg-bar > div {{ height: 100%; border-radius: 8px; }}
.meg-niveau .chiffres {{ display: flex; justify-content: space-between; font-size: .85rem; color: var(--muted); margin-top: .35rem; }}
.meg-niveau .statut {{ font-size: .88rem; margin-top: .55rem; color: var(--ink); }}
.meg-niveau .fiab {{ font-size: .82rem; color: var(--muted); margin-top: .2rem; }}
.meg-chip {{ display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .85rem; font-weight: 600;
  border: 1px solid var(--line); background: #fff; color: var(--ink); margin: 0 .35rem .35rem 0; }}
.meg-terme {{ padding: .7rem 0; border-bottom: 1px solid var(--line); }}
.meg-terme b {{ color: var(--ink); }}
.meg-terme span {{ color: #46586a; }}
[data-testid="stMetric"] {{ background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: .85rem 1.05rem; }}
button[data-baseweb="tab"] p {{ font-size: 1.02rem; font-weight: 600; }}
[data-testid="stFileUploaderDropzone"] {{ background: #fff; border: 2px dashed #c9c1d8; border-radius: 18px; padding: 1.6rem; }}
@media (max-width: 1024px) {{
  .meg-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }}
  .meg-hero {{ padding: 1.8rem 1.6rem; grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); }}
  .meg-hero .titre {{ font-size: 2.6rem; }}
  .meg-art img {{ width: 150px; }}
}}
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding-left: 1rem; padding-right: 1rem; padding-top: 4.5rem; }}
  .meg-grid {{ grid-template-columns: minmax(0, 1fr) !important; gap: .7rem; }}
  .meg-hero {{ padding: 1.4rem 1.2rem; border-radius: 20px; grid-template-columns: minmax(0, 1fr); }}
  .meg-art {{ display: none; }}
  .meg-hero .titre {{ font-size: 2.2rem; }}
  .meg-hero .accroche {{ font-size: 1.15rem; }}
  .meg-hero .texte {{ font-size: 1.02rem; }}
  .meg-head .titre {{ font-size: 1.7rem; }}
  .meg-head .texte {{ font-size: .98rem; }}
  .meg-verdict {{ padding: 1.1rem 1.2rem; border-left-width: 7px; }}
  .meg-verdict .etat {{ font-size: 1.55rem; }}
  .meg-verdict .phrase {{ font-size: 1rem; }}
  .meg-step {{ font-size: .82rem; padding: .3rem .7rem .3rem .35rem; }}
  .meg-card {{ padding: .95rem 1rem; }}
  button[data-baseweb="tab"] p {{ font-size: .9rem; }}
}}
</style>
"""


def style() -> None:
    st.html(CSS)


def _md(texte: str) -> str:
    """Gras markdown (**…**) et retours à la ligne -> HTML, le reste échappé."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(texte, quote=False)).replace("\n", "<br>")


def hero(kicker: str, titre: str, accroche: str, texte: str, badges: list[str]) -> None:
    svg = (Path(__file__).resolve().parents[1] / "assets" / "icone.svg").read_bytes()
    src = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
    perles = "".join(f"<span class='meg-perle' style='width:{t}px;height:{t}px;{pos}'></span>" for t, pos in
                     [(22, "left:12%;top:18%"), (14, "right:14%;top:12%"), (18, "right:8%;bottom:16%")])
    st.html(f"<div class='meg-hero'><div><div class='meg-kicker'>{kicker}</div><div class='titre'>{titre}</div>"
            f"<div class='accroche'>{accroche}</div><div class='texte'>{_md(texte)}</div>"
            f"<div class='meg-badges'>{''.join(f'<span class=meg-badge>{b}</span>' for b in badges)}</div></div>"
            f"<div class='meg-art'>{perles}<img src='{src}' alt='Coquille MEG APP'></div></div>")


def header(titre: str, message: str) -> None:
    """Titre de page et la phrase à retenir."""
    st.html(f"<div class='meg-head'><div class='titre'>{titre}</div><div class='texte'>{_md(message)}</div>"
            f"<div class='trait'></div></div>")


def etapes(actif: int, ou=st) -> None:
    """Fil d'Ariane du parcours : 1 déposer, 2 analyser, 3 lire les résultats."""
    noms = ["Déposer les photos", "Analyser", "Lire les résultats"]
    h = []
    for k, nom in enumerate(noms, start=1):
        cls = "actif" if k == actif else ("fait" if k < actif else "")
        n = "✓" if k < actif else str(k)
        h.append(f"<div class='meg-step {cls}'><span class='n'>{n}</span>{nom}</div>")
    ou.html(f"<div class='meg-steps'>{''.join(h)}</div>")


def carte(icone: str, titre: str, texte: str) -> str:
    return (f"<div class='meg-card'><div class='ico'>{icone}</div><div class='t'>{titre}</div>"
            f"<div class='d'>{_md(texte)}</div></div>")


def grille(cartes: list[str], colonnes: int | None = None) -> None:
    n = colonnes or len(cartes)
    st.html(f"<div class='meg-grid' style='grid-template-columns:repeat({n}, minmax(0, 1fr))'>{''.join(cartes)}</div>")


def verdict(etat: str, objet: str, phrase: str) -> None:
    couleur, icone = ETATS.get(etat, ("#9c9c9c", "•"))
    st.html(f"<div class='meg-verdict' style='--c:{couleur};--fond:{couleur}1f'>"
            f"<div class='objet'>{html.escape(objet)}</div><div class='etat'>{icone} {etat}</div>"
            f"<div class='phrase'>{_md(phrase)}</div></div>")


def niveau(nom: str, prediction: str | None, confiance: float | None, statut: str, fiabilite: str,
           seuil: float, texte_statut: str | None = None) -> str:
    couleur = {"ok": ETATS["Identifié"][0], "incertain": ETATS["Indéterminé"][0]}.get(statut, "#b8b3c2")
    off = "" if statut == "ok" else " off"
    barre = ""
    if confiance is not None:
        barre = (f"<div class='meg-bar'><div style='width:{min(1.0, confiance):.0%};background:{couleur}'></div></div>"
                 f"<div class='chiffres'><span>confiance {confiance:.0%}</span><span>seuil {seuil:.0%}</span></div>")
    return (f"<div class='meg-niveau{off}'><div class='lv'>{nom}</div><div class='pred'>{html.escape(prediction or '—')}</div>"
            f"{barre}<div class='statut'>{texte_statut or statut_niveau(statut)}</div><div class='fiab'>{fiabilite}</div></div>")


def chips(textes: list[str]) -> None:
    st.html("".join(f"<span class='meg-chip'>{html.escape(t)}</span>" for t in textes))


def etat_badge(etat: str) -> str:
    couleur, icone = ETATS.get(etat, ("#9c9c9c", "•"))
    return (f"<span style='background:{couleur}22;border:1px solid {couleur};border-radius:999px;"
            f"padding:2px 10px;font-weight:600;color:{INK}'>{icone} {etat}</span>")


def statut_niveau(statut: str) -> str:
    return {"ok": "✅ Retenu", "incertain": "⚠️ Incertain : sous le seuil",
            "non couvert": "⛔ Branche inconnue du modèle", "—": "Arrêt au niveau précédent"}.get(statut, statut)
