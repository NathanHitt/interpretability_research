# Patches to third-party code

`decompiling_transformers.mbox`: our 9 commits on the decompiler (branch `new-primitives`), on top of
https://github.com/lacoco-lab/decompiling_transformers at `787398b0f4393a90ad02cd8e71be48d1e85d2b21`.

To rebuild `external/decompiling_transformers_prims`:

```
git clone https://github.com/lacoco-lab/decompiling_transformers external/decompiling_transformers_prims
cd external/decompiling_transformers_prims
git checkout -b new-primitives 787398b0f4393a90ad02cd8e71be48d1e85d2b21
git am ../../patches/decompiling_transformers.mbox
```

Regenerate after new commits there with:
`git format-patch --stdout 787398b0f4393a90ad02cd8e71be48d1e85d2b21..new-primitives > ../../patches/decompiling_transformers.mbox`
