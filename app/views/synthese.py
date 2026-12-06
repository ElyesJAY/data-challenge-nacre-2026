import streamlit as st

from app.lib import data
from app.lib.ui import etat_badge, header, missing, source

header("Peut-on identifier la nacre à partir d'imagerie non invasive ?",
       "Oui pour la microstructure, jusqu'au genre, sur des lots jamais vus. La réflectance décrit "
       "l'irisation et propose un protocole plus léger. Et nous disons quand nous ne pouvons pas conclure.")

sc = data.micro_scores()
perm = data.csv("micro_permutation.csv")
mcls = data.csv("macro_classification.csv")
ver = data.csv("verdict_jury.csv")

# ----------------------------------------------------------------- chiffres clés
if sc is None:
    missing("Les scores micro", "python run_micro.py")
else:
    c = st.columns(4)
    for col, lv, nom in zip(c[:3], ["classe", "ordre", "genre"], ["Classe", "Ordre", "Genre"]):
        r = data.score(lv)
        col.metric(f"Micro · {nom}", f"{r.bien_classes}/{r.n_coquillages}",
                   f"bien classés · score équilibré {r.balanced_acc:.2f}", delta_color="off", delta_arrow="off",
                   help=f"Validation par lot caché : chaque lot entier est retiré à tour de rôle. "
                        f"Intervalle de confiance à 95 % (par lot) : {r.ic95_lot_bas:.2f}–{r.ic95_lot_haut:.2f}.")
    if mcls is not None:
        c[3].metric("Macro · Bivalve/Gastéropode", f"{mcls['bien_classes_sur_5'].mean():.1f}/5",
                    "moyenne de 36 essais · hasard 2,5", delta_color="off", delta_arrow="off",
                    help="Seulement 5 individus en macro : aucune configuration ne peut être significative "
                         "(même 5/5 donnerait p = 0,10).")
    if perm is not None:
        p = perm.iloc[0]
        st.caption(f"Test de permutation par lot (classe, {p.n_coquillages} coquillages, {p.n_permutations} tirages) : "
                   f"score réel {p.score_reel:.2f} contre {p.hasard_mediane:.2f} pour le hasard (médiane) — "
                   f"p = {p.p_valeur:.3f}. Le score micro n'est pas un artefact de lot.")

st.divider()

# ----------------------------------------------------------------- verdict jury
st.subheader("Verdict pour les 4 coquillages du jury")
if ver is None:
    missing("Le verdict", "python -m src.common.fusion_macro_micro")
else:
    for r in ver.itertuples():
        a, b, c3 = st.columns([1.2, 1.3, 3])
        a.markdown(f"**{r.individu_id}**  \n<small>{r.n_images_micro} images micro</small>", unsafe_allow_html=True)
        b.markdown(etat_badge(r.etat), unsafe_allow_html=True)
        if r.etat == "Identifié":
            c3.markdown(f"**{r.reponse}**  \n<small>{r.detail}</small>", unsafe_allow_html=True)
        else:
            c3.markdown(f"**Indéterminé** — micro hésitant (P(Bivalve) = {r.p_bivalve_micro:.2f}, seuil 0,65).  \n"
                        f"<small>Aucune classe annoncée. Pistes non démontrées (ressemblance macro à Haliotis, vote ×200 seul) : "
                        f"voir *Fusion & verdict*.</small>", unsafe_allow_html=True)
    st.caption("L'espèce (Pinctada maxima pour lot14 et lot16) n'est pas annoncée : chaque espèce n'existe que dans "
               "un seul lot, elle ne peut pas être validée honnêtement.")
    source("results/verdict_jury.csv", "predictions/micro_jury.csv")

st.divider()

# ----------------------------------------------------------------- chaîne de traitement
st.subheader("La chaîne de traitement")
st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#e6e6e6", fillcolor="#f5f7fa"];
  edge [color="#9c9c9c"];
  subgraph cluster_micro { label="MICRO — microstructure (32 coquillages, 13 lots)"; fontname="Helvetica"; color="#257de0";
    m1 [label="Photo ×200/×500/×1500"]; m2 [label="Recadrage\\n(date retirée)"]; m3 [label="Couleur normalisée\\n+ 8 carrés"];
    m4 [label="DINOv2 gelé\\n768 nombres"]; m5 [label="Régression logistique\\npar niveau"]; m6 [label="Vote des photos\\n+ descente cohérente"];
    m1->m2->m3->m4->m5->m6 }
  subgraph cluster_macro { label="MACRO — réflectance (6 coquillages, lot20)"; fontname="Helvetica"; color="#f47230";
    a1 [label="10 angles × poses"]; a2 [label="Calibration\\n(retouches annulées)"]; a3 [label="Fusion des poses\\n+ masque nacre"];
    a4 [label="Descripteurs d'irisation\\n(reflet, couleur, DINOv2)"]; a5 [label="Ressemblance\\n+ contrôle de domaine"];
    a1->a2->a3->a4->a5 }
  f [label="Fusion à règles fixées a priori\\nle micro décide, le macro vérifie", fillcolor="#fff4d6"];
  v [label="Verdict à 3 états\\nIdentifié / Indéterminé / Hors domaine", fillcolor="#e3f6e8"];
  m6->f; a5->f; f->v
}
""")

# ----------------------------------------------------------------- réponses aux questions du sujet
st.subheader("Réponses aux questions du sujet")
q = {
    "1. Microstructure ou réflectance ? Complémentaires ?":
        "La **microstructure** porte la classification (validée sur 13 lots jamais vus). La **réflectance** n'a que "
        "5 individus d'entraînement : son classifieur est au niveau du hasard, mais elle mesure l'irisation et compare "
        "les coquillages sans effet de lot (tous du lot20). La fusion a été **testée** : elle n'améliore rien quand le "
        "micro est sûr, et le macro n'est pas fiable pour trancher quand il hésite.",
    "2. Quels grossissements ?":
        "En validation par lot, le **×200 seul** classe 28/28 coquillages à la classe, mieux que ×500 (24/28) et "
        "×1500 (23/28). Pour l'ordre, ×1500 aide un peu (16/20 contre 15/20). Voir *Microstructure*.",
    "3. Réflectance : quelles images garder ?":
        "Deux angles (≈ 40° et ≈ 80°) reconnaissent l'individu aussi bien que dix (72 % contre 70 %, hasard 20 %) ; "
        "61 poses suffisent au lieu de 413. Les angles voisins sont redondants (corrélation 0,92–0,95). Voir *Bilan*.",
    "4. Jusqu'à quel niveau ? Catégories difficiles ?":
        "Fiable jusqu'au **genre** (Haliotis / Pinctada). L'**ordre** est le plus dur : les Pinctada du lot04 sont "
        "confondues avec des Trochida, les Trochida du lot20 avec des Lepetellida. L'**espèce** n'est pas testable "
        "honnêtement (une espèce = un seul lot).",
    "5. Incohérences dans la classification ?":
        "Les Trochida du lot20 (ind3, ind4) ressemblent à des Haliotis, en supervisé comme en non supervisé — limite du "
        "modèle ou étiquette à vérifier. Biais de lot : date incrustée (retirée par recadrage), couleur propre à chaque "
        "séance (corrigée), ouverture f/5,6 confondue avec les bivalves en macro.",
    "6. Peu de données : quelle approche ? Non supervisé ?":
        "DINOv2 **gelé** (aucun réentraînement) + un modèle simple (régression logistique) + validation par lot. "
        "Le non supervisé (carte UMAP, groupes KMeans) sert à **contrôler** : il retrouve les ordres et repère "
        "lot20_ind4, mais ses groupes collent autant au lot qu'à la biologie (accord ≈ 0,3 sur 1).",
}
for k, v in q.items():
    with st.expander(k):
        st.markdown(v)
