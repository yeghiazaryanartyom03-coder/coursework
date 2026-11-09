# Կուրսային աշխատանք

Թեմա՝ **Կուլբակ-Լեյբլերի դիվերգենցիայի կիրառությունը վիճակագրական վարկածների ստուգման խնդրում**

## Ֆայլեր

- `coursework.tex` — հիմնական LaTeX տարբերակը,
- `coursework.pdf` — պատրաստի PDF,
- `coursework.md` — նույն բովանդակությունը Markdown ձևաչափով (համարակալումը և հղումները համընկնում են PDF-ի հետ),
- `references.bib` — գրականության ցանկը BibTeX ձևաչափով (համապատասխանում է `coursework.tex`-ի `thebibliography`-ին),
- `figures/` — գրաֆիկները (`.pdf`՝ LaTeX-ի համար, `.png`՝ Markdown-ի համար),
- `ArmenianText.ttf` — հիմնական տառատեսակը։

## PDF հավաքում

```bash
xelatex coursework.tex
xelatex coursework.tex
xelatex coursework.tex
```


## Հաշվարկների վերարտադրում

Python-ի կախվածությունները տեղադրելու համար՝

```bash
python -m pip install numpy scipy pandas matplotlib
```

Այնուհետև նույն թղթապանակից գործարկել՝

```bash
python reproduce.py
```

Ծրագիրը կստեղծի `results/` պանակը՝ ճշգրիտ վերջավոր-ընտրանքային աղյուսակով,
նորմալ մոտարկման և սխալների գրաֆիկներով, ինչպես նաև Մոնտե Կառլոյի
ստուգման հաշվետվությամբ։

LaTeX տարբերակը հավաքվում է XeLaTeX-ով՝

```bash
xelatex coursework.tex
xelatex coursework.tex
xelatex coursework.tex
```


## Structural revision
The supplementary theoretical material is now Chapter 4 in the main body, placed before the conclusion. It uses the same Arabic chapter and section numbering as the rest of the coursework. The abstract is titled «Ամփոփագիր» and remains before the introduction. The bibliography follows the conclusion.
