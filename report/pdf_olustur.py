"""report/rapor.md dosyasından report/rapor.pdf oluşturur.

Kullanım (proje kök klasöründen):
    python report/pdf_olustur.py

Markdown'ın raporda kullanılan alt kümesini destekler: başlıklar (#, ##, ###), paragraflar,
madde ve numaralı listeler, tablolar, görseller (![başlık](yol)), kalın/italik/kod ve bağlantılar.
Türkçe karakterler için matplotlib ile gelen DejaVu Sans yazı tipi kullanılır.
"""

import re
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

KLASOR = Path(__file__).resolve().parent
KAYNAK = KLASOR / "rapor.md"
HEDEF = KLASOR / "rapor.pdf"

# ------------------------------------------------------------------ yazı tipleri
FONT_DIZINI = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
for ad, dosya in [("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                  ("DejaVu-Italic", "DejaVuSans-Oblique.ttf"), ("DejaVu-BoldItalic", "DejaVuSans-BoldOblique.ttf"),
                  ("DejaVuMono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(ad, str(FONT_DIZINI / dosya)))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Italic",
                              boldItalic="DejaVu-BoldItalic")

VURGU = colors.HexColor("#B5582A")
KOYU = colors.HexColor("#222222")
GRI = colors.HexColor("#666666")

S = {
    "baslik": ParagraphStyle("baslik", fontName="DejaVu-Bold", fontSize=24, leading=30, alignment=TA_CENTER,
                             textColor=KOYU, spaceAfter=10),
    "alt_baslik": ParagraphStyle("alt_baslik", fontName="DejaVu", fontSize=13, leading=18, alignment=TA_CENTER,
                                 textColor=GRI, spaceAfter=40),
    "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=14.5, leading=19, textColor=VURGU,
                         spaceBefore=16, spaceAfter=8, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName="DejaVu-Bold", fontSize=11.5, leading=15, textColor=KOYU,
                         spaceBefore=10, spaceAfter=5, keepWithNext=1),
    "metin": ParagraphStyle("metin", fontName="DejaVu", fontSize=9.6, leading=14, alignment=TA_JUSTIFY,
                            textColor=KOYU, spaceAfter=6),
    "liste": ParagraphStyle("liste", fontName="DejaVu", fontSize=9.6, leading=13.5, textColor=KOYU),
    "tablo": ParagraphStyle("tablo", fontName="DejaVu", fontSize=8.2, leading=10.5, textColor=KOYU),
    "tablo_bas": ParagraphStyle("tablo_bas", fontName="DejaVu-Bold", fontSize=8.2, leading=10.5,
                                textColor=colors.white),
    "sekil": ParagraphStyle("sekil", fontName="DejaVu-Italic", fontSize=8.5, leading=11, alignment=TA_CENTER,
                            textColor=GRI, spaceBefore=3, spaceAfter=10),
    "icindekiler": ParagraphStyle("icindekiler", fontName="DejaVu-Bold", fontSize=14.5, leading=19,
                                  textColor=VURGU, spaceAfter=10),
    "toc1": ParagraphStyle("toc1", fontName="DejaVu", fontSize=10, leading=16, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="DejaVu", fontSize=9, leading=13, leftIndent=16, textColor=GRI),
}


# ------------------------------------------------------------------ satır içi biçimlendirme
def satir_ici(metin):
    metin = metin.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    kodlar = []

    def kod_sakla(m):
        kodlar.append(m.group(1))
        return f"\x00{len(kodlar) - 1}\x00"

    metin = re.sub(r"`([^`]+)`", kod_sakla, metin)
    metin = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#B5582A">\1</link>', metin)
    metin = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", metin)
    metin = re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"<i>\1</i>", metin)
    metin = re.sub(r'(?<![="\w>])(https?://[^\s<"]+)', r'<link href="\1" color="#B5582A">\1</link>', metin)
    return re.sub(r"\x00(\d+)\x00",
                  lambda m: f'<font face="DejaVuMono" size="8.3">{kodlar[int(m.group(1))]}</font>', metin)


# ------------------------------------------------------------------ blok dönüştürücüler
def _duz(metin):
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", metin).replace("**", "").replace("*", "")


def sutun_genislikleri(hucreler, baslik_var, genislik):
    """Her sütuna en uzun kelimesinin sığacağı kadar en az genişlik verir, kalan alanı
    sütunlardaki metin uzunluğuna göre paylaştırır."""
    dolgu = 17  # hücre iç boşluğu (6 + 6 pt) + güvenlik payı
    en_az, agirlik = [], []
    for j in range(len(hucreler[0])):
        kelime_gen, toplam = 0, 0
        for i, satir in enumerate(hucreler):
            kalin = baslik_var and i == 0
            for parca in re.split(r"(`[^`]+`)", satir[j]):
                kod = parca.startswith("`")
                yazi = _duz(parca.strip("`"))
                font = "DejaVuMono" if kod else ("DejaVu-Bold" if kalin or "**" in parca else "DejaVu")
                for kelime in yazi.split():
                    kelime_gen = max(kelime_gen, pdfmetrics.stringWidth(kelime, font, 8.2))
                toplam += pdfmetrics.stringWidth(yazi, font, 8.2)
        en_az.append(min(kelime_gen + dolgu, genislik * 0.45))
        agirlik.append(toplam / len(hucreler))
    kalan = genislik - sum(en_az)
    if kalan <= 0:
        return [genislik * e / sum(en_az) for e in en_az]
    return [e + kalan * a / sum(agirlik) for e, a in zip(en_az, agirlik)]


def tablo_olustur(satirlar, genislik):
    # Kaçışlı dikey çizgi (\|) hücre ayırıcı sayılmaz, hücre içinde "|" olarak gösterilir
    hucreler = [[h.strip().replace("\\|", "|") for h in re.split(r"(?<!\\)\|", s.strip().strip("|"))]
                for s in satirlar]
    hucreler = [s for s in hucreler if not all(re.fullmatch(r":?-{3,}:?", h) for h in s)]
    baslik_var = any(h for h in hucreler[0])
    if not baslik_var:
        hucreler = hucreler[1:]
    sutun_sayisi = len(hucreler[0])
    sutun_gen = sutun_genislikleri(hucreler, baslik_var, genislik)
    veri = []
    for i, satir in enumerate(hucreler):
        stil = S["tablo_bas"] if (baslik_var and i == 0) else S["tablo"]
        veri.append([Paragraph(satir_ici(h), stil) for h in satir])
    tablo = Table(veri, colWidths=sutun_gen, repeatRows=1 if baslik_var else 0, hAlign="LEFT")
    stiller = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1 if baslik_var else 0), (-1, -1), [colors.white, colors.HexColor("#F7F3F0")]),
    ]
    if baslik_var:
        stiller.append(("BACKGROUND", (0, 0), (-1, 0), VURGU))
    tablo.setStyle(TableStyle(stiller))
    return [tablo, Spacer(1, 8)]


def gorsel_olustur(baslik, yol, genislik, yukseklik):
    dosya = KLASOR / yol
    g, y = ImageReader(str(dosya)).getSize()
    # Notebook grafikleri 110 dpi; küçük grafikler doğal boyutlarında, büyükler sayfa genişliğinde gösterilir
    olcek = min(genislik / g, yukseklik * 0.42 / y, 72 / 110 * 1.05)
    return [KeepTogether([Image(str(dosya), width=g * olcek, height=y * olcek),
                          Paragraph(satir_ici(baslik), S["sekil"])])]


def liste_olustur(maddeler, numarali):
    girinti = 20 if numarali and len(maddeler) >= 10 else 14
    ogeler = [ListItem(Paragraph(satir_ici(m), S["liste"]), leftIndent=girinti, spaceAfter=3) for m in maddeler]
    return [ListFlowable(ogeler, bulletType="1" if numarali else "bullet", start="1" if numarali else "•",
                         bulletFormat="%s." if numarali else "%s",
                         leftIndent=girinti, bulletFontName="DejaVu", bulletFontSize=9, bulletColor=VURGU),
            Spacer(1, 4)]


def markdown_donustur(metin, genislik, yukseklik):
    akis = []
    satirlar = metin.splitlines()
    i = 0
    paragraf = []
    kapak = {"alt_baslik": False}

    def paragrafi_bitir():
        if paragraf:
            stil = S["alt_baslik"] if kapak["alt_baslik"] else S["metin"]
            kapak["alt_baslik"] = False
            akis.append(Paragraph(satir_ici(" ".join(paragraf)), stil))
            paragraf.clear()

    while i < len(satirlar):
        s = satirlar[i]
        if not s.strip():
            paragrafi_bitir()
            i += 1
        elif s.startswith("# "):
            paragrafi_bitir()
            akis += [Spacer(1, 3.5 * cm), Paragraph(satir_ici(s[2:]), S["baslik"])]
            kapak["alt_baslik"] = True  # başlıktan sonraki paragraf alt başlıktır
            i += 1
        elif s.startswith("## "):
            paragrafi_bitir()
            if s[3:].startswith("1. "):  # ilk numaralı bölüm yeni sayfada başlar
                akis.append(PageBreak())
            akis.append(Paragraph(satir_ici(s[3:]), S["h2"]))
            i += 1
        elif s.startswith("### "):
            paragrafi_bitir()
            akis.append(Paragraph(satir_ici(s[4:]), S["h3"]))
            i += 1
        elif s.startswith("!["):
            paragrafi_bitir()
            m = re.match(r"!\[(.*)\]\((.*)\)", s)
            akis += gorsel_olustur(m.group(1), m.group(2), genislik, yukseklik)
            i += 1
        elif s.startswith("|"):
            paragrafi_bitir()
            blok = []
            while i < len(satirlar) and satirlar[i].startswith("|"):
                blok.append(satirlar[i])
                i += 1
            akis += tablo_olustur(blok, genislik)
        elif re.match(r"^(- |\d+\. )", s):
            paragrafi_bitir()
            numarali = bool(re.match(r"^\d+\. ", s))
            maddeler = []
            while i < len(satirlar) and re.match(r"^(- |\d+\. )", satirlar[i]):
                maddeler.append(re.sub(r"^(- |\d+\. )", "", satirlar[i]))
                i += 1
            akis += liste_olustur(maddeler, numarali)
        else:
            paragraf.append(s.strip())
            i += 1
    paragrafi_bitir()
    return akis


# ------------------------------------------------------------------ belge
class RaporBelgesi(BaseDocTemplate):
    def __init__(self, dosya, **kw):
        super().__init__(dosya, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm,
                         bottomMargin=2 * cm, title="Otel Rezervasyonu İptal Tahmini", **kw)
        cerceve = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="normal")
        self.addPageTemplates([PageTemplate(id="sayfa", frames=[cerceve], onPage=self.sayfa_numarasi)])

    def sayfa_numarasi(self, canvas, belge):
        if belge.page > 1:
            canvas.setFont("DejaVu", 8)
            canvas.setFillColor(GRI)
            canvas.drawCentredString(A4[0] / 2, 1.1 * cm, str(belge.page))

    def afterFlowable(self, akis):
        if isinstance(akis, Paragraph) and akis.style.name in ("h2", "h3"):
            seviye = 0 if akis.style.name == "h2" else 1
            metin = akis.getPlainText()
            anahtar = f"bolum-{self.seq.nextf('bolum')}"
            self.canv.bookmarkPage(anahtar)
            self.canv.addOutlineEntry(metin, anahtar, level=seviye, closed=seviye > 0)
            self.notify("TOCEntry", (seviye, metin, self.page, anahtar))


def main():
    belge = RaporBelgesi(str(HEDEF))
    akis = markdown_donustur(KAYNAK.read_text(encoding="utf-8"), belge.width, belge.height)

    # İçindekiler: "Özet" bölümünden sonra, ilk numaralı bölümden önce
    icindekiler = TableOfContents()
    icindekiler.levelStyles = [S["toc1"], S["toc2"]]
    ilk_bolum = next(i for i, a in enumerate(akis) if isinstance(a, PageBreak))
    akis[ilk_bolum:ilk_bolum] = [PageBreak(), Paragraph("İçindekiler", S["icindekiler"]), icindekiler]

    belge.multiBuild(akis)
    print(f"Oluşturuldu: {HEDEF}")


if __name__ == "__main__":
    main()
