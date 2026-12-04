# Online Object Assets (`assets/objects/`)

Place each trackable rigid object in its own subdirectory with a **metric CAD mesh** (units in **meters**) and an optional BOP-format `symmetry.json`:

```text
assets/objects/
├── medbox/
│   ├── mesh/
│   │   ├── mesh.obj
│   │   ├── mesh.mtl
│   │   └── *.png              # optional UV textures
│   └── symmetry.json          # optional BOP-compatible symmetry file ("m" or "mm")
├── teabox/
│   └── mesh/
│       └── mesh.obj
└── custom_object/
    └── custom_object.ply      # .obj / .ply directly or under mesh/
```

- `src/run_online.py` automatically discovers all valid object directories under `assets/objects/` (overridable via `--objects_dir`).
- In **Model-Free** mode, clicking **`Save CAD`** or one-click **`Save & Add Multi`** in the GUI exports the reconstructed textured mesh directly into `assets/objects/<name>/mesh/mesh.obj`, making it immediately available for single- or multi-object Model-Based tracking.
- Rendered 162-view CNOS templates and DINOv3 reference descriptors are fingerprinted and cached separately under `cache/templates/<object_name>/` (auto-rebuilt when mesh/parameters change).
- Subdirectories under `assets/objects/` (large `.obj`/`.ply`/texture assets) are ignored by Git.
