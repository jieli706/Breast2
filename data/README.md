# Data paths

Provider-controlled raw datasets are intentionally not stored here. Download them from the locations in [`../DATA_SOURCES.md`](../DATA_SOURCES.md) and follow the path conventions used by the acquisition and preprocessing scripts.

The main conventions are:

```text
data/
|-- raw/          # downloaded provider files; ignored by Git
`-- processed/    # locally generated matrices, predictions, and metadata
```

Both directories can be created locally as needed. Do not commit credentials, access tokens, signed URLs, restricted datasets, or large intermediate matrices.

The repository contains only aggregated CSV summaries under `out/tables/`.
