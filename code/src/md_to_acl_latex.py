import re, subprocess, sys
md = open(sys.argv[1], encoding='utf-8').read()
lines = md.split('\n')
title = re.sub(r'\s*\(draft\)\s*$', '', lines[0].lstrip('# ').strip())
body = md.split('## Abstract', 1)[1]
abstract, rest = body.split('\n## 1 ', 1)
rest = '## 1 ' + rest
# citations
subs = [
 (r'Solmi et al\. \(2021\) put', r'\\citet{solmi2021} put'),
 (r'\(Solmi et al\., 2021\)', r'\\citep{solmi2021}'),
 (r'Solmi et al\. \(2021\):', r'\\citet{solmi2021}:'),
 (r'PsySym \(Zhang et al\., EMNLP 2022\)', r'PsySym \\citep{zhang2022psysym}'),
 (r'ANGST \(Hengle et al\., EMNLP 2024\)', r'ANGST \\citep{hengle2024angst}'),
 (r'Low et al\. \(JMIR 2020\)', r'\\citet{low2020}'),
 (r'Zhu et al\. \(JMIR 2023\)', r'\\citet{zhu2023}'),
 (r'De Lijster et al\. \(2017\)', r'\\citet{delijster2017}'),
 (r'\(Viani et al\., 2021; Chen et al\., 2026\)', r'\\citep{viani2021,chen2026}'),
 (r'\(MacAvaney et al\., 2018\)', r'\\citep{macavaney2018rsdd}'),
 (r'\*\*RoBERTa\.\*\* roberta-base', r'**RoBERTa.** roberta-base \\citep{liu2019roberta}'),
 (r'Per-label Cohen’s kappa between', r'Per-label Cohen’s kappa \\citep{cohen1960} between'),
 (r'\n\nFull literature map:[^\n]*\n', '\n'),
 (r' Full guide: \[symptom labelling guide\]\([^)]*\)\.', ' The full guide is released with our code.'),
]
for a, b in subs:
    n = len(re.findall(a, rest)); rest = re.sub(a, b, rest)
    if n == 0: print('WARN no match:', a)
# tables -> raw latex
def tab(m):
    rows = [r.strip().strip('|').split('|') for r in m.group(0).strip().split('\n')]
    rows = [[c.strip().replace('\\~', '$\\sim$').replace('_', '\\_').replace('\\\\_', '\\_') for c in r] for r in rows if not set(''.join(r)) <= set('- :')]
    n = len(rows[0])
    out = ['```{=latex}', '\\begin{table*}[t]\\centering\\small', '\\begin{tabular}{l' + 'c' * (n - 1) + '}', '\\hline',
           ' & '.join('\\textbf{%s}' % c for c in rows[0]) + ' \\\\', '\\hline']
    out += [' & '.join(r) + ' \\\\' for r in rows[1:]]
    out += ['\\hline', '\\end{tabular}', '\\end{table*}', '```']
    return '\n'.join(out) + '\n'
caps=iter(['Onset extractor scores against the gold set.','Symptom detection on posts 37 to 150 (n = 114): micro and macro F1 against each annotator and their average.','Share of posts (percent) with each symptom label by onset stage, with Holm-corrected chi-square p-values.'])
rest = re.sub(r'(?m)(^\|.*\|\s*\n)+', lambda m: tab(m).replace('\\end{tabular}', '\\end{tabular}\n\\caption{%s}' % next(caps)), rest)
# headings: numbered -> \section, others -> \section*
rest = re.sub(r'(?m)^## \d+ (.*)$', r'# \1', rest)
rest = re.sub(r'(?m)^## (Limitations|Ethics statement and LLM use)$', r'# \1 {-}', rest)
def pandoc(s):
    return subprocess.run(['pandoc', '-f', 'markdown+raw_tex+raw_attribute', '-t', 'latex', '--wrap=none'], input=s, capture_output=True, text=True, check=True).stdout
btex = pandoc(rest).replace('\\section{', '\\section{').replace('\\tightlist\n', '')
btex = btex.replace('\\section*{Limitations}\\label{limitations}', '\\section*{Limitations}')
btex = btex.replace('χ²', r'$\chi^2$').replace('χ', r'$\chi$')
atex = pandoc(abstract.strip())
doc = r'''\documentclass[11pt]{article}
\usepackage[final]{acl}
\usepackage{times}
\usepackage{latexsym}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{graphicx}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\title{%s}
\author{Beata-Hajnalka Berecki \\ Data Science Master \\ University of Bucharest \And
Caius Buhatel \\ Data Science Master \\ University of Bucharest}
\begin{document}
\maketitle
\begin{abstract}
%s
\end{abstract}
%s
\bibliography{refs}
\end{document}
''' % (title, atex, btex)
open('paper.tex', 'w', encoding='utf-8').write(doc)
