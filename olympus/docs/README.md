# Architecture diagrams

Build an individual diagram from this directory with a LaTeX installation
that provides standalone, TikZ and the required fonts.

```bash
pdflatex -halt-on-error architecture_simplified.tex
```

The source files cover the system overview, the thin layout, socket handoff,
the Astraea service and RayNet. Each produces one PDF. To regenerate a
return curve from training logs, run
`python olympus/docs/plot_returns_by_environment.py --help` from the project root.
