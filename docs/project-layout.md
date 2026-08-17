# Where the files go

```bash
olink-panel init ~/analysis/my-cohort
```

or, in code:

```python
from olink_panel import ProjectLayout

paths = ProjectLayout.at("~/analysis/my-cohort").create()
```

```text
analysis-project/
├── data/
│   ├── raw/        vendor exports, exactly as received — read-only
│   └── interim/    derived from raw, disposable by definition
├── results/        tables an analysis produced
├── figures/        images, each beside its .caption.txt sidecar
├── reports/        the documents a person reads
└── .gitignore      excludes data/
```

**The directories do not appear on their own.** Importing the package never touches
your filesystem. Existing directories, an existing `.gitignore` and an existing
`data/raw/README.md` are all left alone.

## `data/raw/` is read-only

If a value needs correcting, the correction belongs in the code that reads the file,
where it is visible, reviewable and reversible. A raw export edited in place cannot
be re-derived, and nothing downstream can tell you what changed.

`create()` drops a README there saying so, and recording that each file should carry
its origin, its arrival date and its SHA-256.

## `data/` is excluded from version control; `results/` and `figures/` are not

Aggregate outputs are usually safe to commit — but "usually" is doing real work in
that sentence, so the generated `.gitignore` names the files that typically are not.
Anything matching `*prediction*`, `*score*` or `*_by_sample*` carries one row per
subject, and belongs with the data rather than with the results.

## Nothing else requires this

No function in the package asks where its inputs came from or where its outputs go.
Adopt the layout, ignore it, or point `ProjectLayout` at a tree you already have.
