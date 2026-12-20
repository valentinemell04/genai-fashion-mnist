"""Version Word du rapport, à modifier à la main : python rapport_word.py -> Rapport_Mellone_Valentine_Jouini_Adam.docx
Lit rapport.html (fait par rapport.py) et refait la même mise en page avec python-docx."""
import base64, io, re
from bs4 import BeautifulSoup, NavigableString
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

POLICE, TAILLE = "Segoe UI", 9
ROSE, FONCE, GRIS = RGBColor(0xB0, 0x2A, 0x5B), "273142", RGBColor(0x66, 0x66, 0x66)
VERT, ROUGE = RGBColor(0x1E, 0x7B, 0x34), RGBColor(0xB0, 0x20, 0x20)

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = Cm(1.5); s.top_margin = s.bottom_margin = Cm(1.2)
LARGEUR = 21 - 3.0
st = doc.styles["Normal"]; st.font.name = POLICE; st.font.size = Pt(TAILLE)
st.element.rPr.rFonts.set(qn("w:eastAsia"), POLICE)
st.paragraph_format.space_after = Pt(3); st.paragraph_format.line_spacing = 1.0


def ombre(cellule, couleur):
    tcPr = cellule._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), couleur); tcPr.append(sh)


def marges_cellule(table, haut=30, cote=60):
    tblPr = table._tbl.tblPr; m = OxmlElement("w:tblCellMar")
    for k, v in (("top", haut), ("bottom", haut), ("left", cote), ("right", cote)):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblPr.append(m)


def bordures(table, couleur="D0D4DC"):
    tblPr = table._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for k in ("top", "bottom", "insideH"):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), couleur); b.append(e)
    for k in ("left", "right", "insideV"):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


def runs(par, noeud, gras=False, ital=False, taille=None, couleur=None, mono=False, exp=False):
    for c in noeud.children:
        if isinstance(c, NavigableString):
            t = re.sub(r"\s+", " ", str(c))
            if not t.strip() and not t:
                continue
            r = par.add_run(t); r.bold = gras or None; r.italic = ital or None
            if taille: r.font.size = Pt(taille)
            if couleur: r.font.color.rgb = couleur
            if mono: r.font.name = "Consolas"
            if exp: r.font.superscript = True
        elif c.name == "br":
            par.add_run().add_break()
        elif c.name in ("b", "strong"):
            runs(par, c, True, ital, taille, couleur, mono, exp)
        elif c.name in ("i", "em"):
            runs(par, c, gras, True, taille, couleur, mono, exp)
        elif c.name == "code":
            runs(par, c, gras, ital, taille, couleur, True, exp)
        elif c.name == "sup":
            runs(par, c, gras, ital, taille, couleur, mono, True)
        elif c.name == "small":
            runs(par, c, gras, ital, (taille or TAILLE) - 2, couleur, mono, exp)
        elif c.name == "mark":
            runs(par, c, gras, ital, taille, couleur, mono, exp)
        else:
            cl = c.get("class") or []
            coul = VERT if "plus" in cl else ROUGE if "moins" in cl else couleur
            runs(par, c, gras, ital, taille, coul, mono, exp)


def nettoie(par):
    # enlève les espaces en début de paragraphe
    if par.runs:
        par.runs[0].text = par.runs[0].text.lstrip()
        par.runs[-1].text = par.runs[-1].text.rstrip()


def paragraphe(noeud, **k):
    p = doc.add_paragraph(); runs(p, noeud, **k); nettoie(p); return p


def image(b64, largeur_cm, cible=None):
    flux = io.BytesIO(base64.b64decode(b64.split(",", 1)[1]))
    if cible is None:
        doc.add_picture(flux, width=Cm(largeur_cm)); return
    cible.add_run().add_picture(flux, width=Cm(largeur_cm))


def tableau(t, petite=False):
    lignes = t.find_all("tr")
    grille, occupe = [], {}
    for i, tr in enumerate(lignes):
        j = 0
        for cel in tr.find_all(["td", "th"]):
            while (i, j) in occupe: j += 1
            cs, rs = int(cel.get("colspan", 1)), int(cel.get("rowspan", 1))
            grille.append((i, j, cs, rs, cel, tr))
            for a in range(rs):
                for b in range(cs): occupe[(i + a, j + b)] = True
            j += cs
    ncol = max(j + cs for i, j, cs, rs, c, tr in grille)
    tb = doc.add_table(rows=len(lignes), cols=ncol); tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = True; marges_cellule(tb); bordures(tb)
    taille = 7.6 if petite else 8.3
    num = "num" in (t.get("class") or [])
    for i, j, cs, rs, cel, tr in grille:
        c = tb.cell(i, j)
        if cs > 1 or rs > 1: c = c.merge(tb.cell(i + rs - 1, j + cs - 1))
        p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
        entete = cel.name == "th"
        trcl = tr.get("class") or []
        ccl = cel.get("class") or []
        coul = RGBColor(255, 255, 255) if entete else VERT if "plus" in ccl else ROUGE if "moins" in ccl else GRIS if "ref" in trcl else None
        runs(p, cel, gras=entete or "plus" in ccl or "moins" in ccl, ital="var" in trcl, taille=taille, couleur=coul)
        nettoie(p)
        if entete: ombre(c, FONCE)
        if "ref" in trcl: ombre(c, "F3F5F8")
        if num and j > 0: p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        if "center" in (cel.get("style") or ""): p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # le tableau reste d'un seul bloc (pas coupé entre deux pages)
    for k, row in enumerate(tb.rows):
        trPr = row._tr.get_or_add_trPr(); e = OxmlElement("w:cantSplit"); trPr.append(e)
        if True:  # la légende reste aussi avec le tableau
            for c in row.cells:
                for q in c.paragraphs: q.paragraph_format.keep_with_next = True
    return tb


def legende(noeud):
    p = paragraphe(noeud, taille=7.8, couleur=GRIS); p.paragraph_format.space_after = Pt(5)


def erreurs(div):
    titre = div.find(class_="niv")
    p = doc.add_paragraph(); r = p.add_run(titre.get_text(strip=True)); r.bold = True; r.font.size = Pt(9)
    p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(4); p.paragraph_format.keep_with_next = True
    cartes = div.find_all(class_="err")
    tb = doc.add_table(rows=1, cols=len(cartes)); tb.autofit = False; marges_cellule(tb, 0, 40)
    for k, carte in enumerate(cartes):
        c = tb.cell(0, k); c.width = Cm(LARGEUR / len(cartes))
        p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(1)
        image(carte.img["src"], 1.25, p)
        q = c.add_paragraph(); q.paragraph_format.space_after = Pt(0); q.paragraph_format.line_spacing = 1.0
        runs(q, carte.p, taille=7.2); nettoie(q)


def bloc(n):
    for c in n.children:
        if isinstance(c, NavigableString) or c.name is None:
            continue
        cl = c.get("class") or []
        if c.name == "header":
            h = doc.add_paragraph(); r = h.add_run(c.h1.get_text(strip=True)); r.bold = True; r.font.size = Pt(15)
            h.paragraph_format.space_after = Pt(2)
            for p in c.find_all(["p", "div"]): paragraphe(p, taille=8.5, couleur=GRIS).paragraph_format.space_after = Pt(4)
        elif c.name == "h2":
            p = doc.add_paragraph(); r = p.add_run(c.get_text(strip=True)); r.bold = True; r.font.size = Pt(12.5)
            r.font.color.rgb = ROSE; p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
        elif c.name == "h3":
            p = doc.add_paragraph(); r = p.add_run(c.get_text(strip=True)); r.bold = True; r.font.size = Pt(10)
            p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
        elif c.name == "p":
            legende(c) if "leg" in cl else paragraphe(c)
        elif c.name == "ul":
            for li in c.find_all("li", recursive=False):
                p = doc.add_paragraph(style="List Bullet"); runs(p, li); nettoie(p)
                p.paragraph_format.space_after = Pt(1)
        elif c.name == "table":
            tableau(c, petite="t1" in cl)
        elif c.name == "img":
            image(c["src"], LARGEUR * 0.84); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
        elif "errs" in cl:
            erreurs(c)
        else:
            bloc(c)


html = BeautifulSoup(open("rapport.html", encoding="utf-8").read(), "html.parser")
bloc(html.body)
doc.save("Rapport_Mellone_Valentine_Jouini_Adam.docx")
print("Rapport_Mellone_Valentine_Jouini_Adam.docx écrit")
