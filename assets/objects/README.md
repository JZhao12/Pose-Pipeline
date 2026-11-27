# Online Object Assets (`assets/objects/`)

Place each trackable rigid object in its own subdirectory with a **metric CAD mesh** (units in **meters**):

```text
assets/objects/
├── medbox/
│   └── mesh/
│       ├── mesh.obj
│       ├── mesh.mtl
│       └── *.png          # optional textures
├── teabox/
│   └── mesh/
│       └── mesh.obj
└── custom_object/
    └── custom_object.ply  # also supported (.obj / .ply directly or under mesh/)
```

- `src/run_online.py` automatically discovers all valid object directories under `assets/objects/` (overridable via `--objects_dir`).
- Rendered CNOS templates and reference features are cached separately under `cache/templates/<object_name>/`.
- Subdirectories under `assets/objects/` (large `.obj`/`.ply`/texture assets) are ignored by Git.
