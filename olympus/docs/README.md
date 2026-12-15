# Architecture diagrams

The LaTeX sources cover the system overview, socket and flow handoffs, the
Astraea service and RayNet. Build a PDF from this directory with a LaTeX
installation that includes standalone, TikZ and the required fonts.

```bash
pdflatex -halt-on-error architecture_simplified.tex
```

For a return curve from training logs, run
`python olympus/docs/plot_returns_by_environment.py --help` from the repository root.
