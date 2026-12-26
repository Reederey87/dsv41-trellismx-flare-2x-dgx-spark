# DeepSeek-V4.1-Flash-1214 TrellisMX v2 on 2x DGX Spark

A kit to run the 2.445 bits-per-weight TrellisMX v2 build of DeepSeek-V4.1-Flash-1214 on two
NVIDIA DGX Spark (GB10) machines with the NVIDIA Hyperflare (Flare) v0.7.11 engine.

The published package of this model only runs on a single machine with two RTX PRO 6000 cards.
It cannot run on DGX Spark. The plan is to add the missing pieces so the model can be rebuilt for
two Sparks, in five steps:

1. A loader that turns the trained weights into safe files and maps every tensor to the model,
   plus the speculative drafter. **Done (Mac only, tested; no kernels yet).**
2. The decoding kernels, ported to the GB10 chip.
3. The engine build and a small test export across both machines.
4. The full export and the quality and speed tests.
5. The production switch, with the current model kept as the rollback.

Status: step 1 is done. Nothing runs on the Sparks yet, and the export gate refuses every export
until the step 2 kernels exist. Design and findings: `docs/wave-1-loader-drafter.md`.

## Layout

| Path | What |
|---|---|
| `overlay/hyperflare_recipes/recipes/deepseek41/npk2/` | NPK2 contract, schema adapter, provenance map, loader, export gate, drafter. Installed into a recipes checkout. |
| `patches/recipes/` | Small patches to the pinned recipes commit. |
| `tools/` | Header fetcher, safe `.pt` converter, input lock builder, overlay installer. |
| `recipes/inputs.lock.json` | Pinned inputs: HF commits, file hashes and sizes, upstream commits. Generated. |
| `tests/` | Unit tests (synthetic tensors plus real headers). |
| `docs/` | Wave notes and research. |

## Running the tests

```bash
uv sync
DSV41_INPUTS=/path/to/inputs-isolated uv run pytest -q
```

`DSV41_INPUTS` points to the isolated input folder: model metadata, fetched headers, the vetted
conversion index and the small adapter files (about 15 MB). The large rank files and base weights
are never needed on the Mac. Tests that need the folder skip when it is absent; the synthetic tests
always run.

## Installing the overlay into a recipes checkout

```bash
uv run python tools/install_overlay.py /path/to/hyperflare-recipes --dry-run
uv run python tools/install_overlay.py /path/to/hyperflare-recipes
```

The installer refuses a checkout that is not at the pinned commit, is not clean, or already has the
package.

Licence: Apache-2.0. See `NOTICE` and `CREDITS.md` for the projects this kit builds on.
