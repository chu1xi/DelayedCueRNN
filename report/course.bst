ENTRY { author title journal booktitle year volume pages doi url } {} {}

FUNCTION {start}
{ "\begin{thebibliography}{9}" write$ newline$ }

FUNCTION {prefix}
{ "\bibitem{" cite$ * "}" * write$ newline$
  author #1 "{vv~}{ll}{, f.}" format.name$ write$
  author num.names$ #1 >
    { " et~al." write$ }
    'skip$
  if$
  " (" year * "). " * write$
  title write$ ". " write$
}

FUNCTION {suffix}
{ volume empty$ 'skip$ { ", " volume * write$ } if$
  pages empty$ 'skip$ { ", " pages * write$ } if$
  ". " write$
  doi empty$
    { url empty$ 'skip$ { "\href{" url * "}{PMLR}" * write$ } if$ }
    { "\href{https://doi.org/" doi * "}{doi:" * doi * "}" * write$ }
  if$
  newline$
}

FUNCTION {article} { prefix journal write$ suffix }
FUNCTION {inproceedings} { prefix booktitle write$ suffix }
FUNCTION {end} { "\end{thebibliography}" write$ newline$ }

READ
EXECUTE {start}
ITERATE {call.type$}
EXECUTE {end}
