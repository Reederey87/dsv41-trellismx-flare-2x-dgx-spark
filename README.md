# DeepSeek-V4.1-Flash-1214 TrellisMX v2 on 2x DGX Spark

A kit to run the 2.445 bits-per-weight TrellisMX v2 build of DeepSeek-V4.1-Flash-1214 on two
NVIDIA DGX Spark (GB10) machines with the NVIDIA Hyperflare (Flare) v0.7.11 engine.

The published package of this model only runs on a single machine with two RTX PRO 6000 cards.
It cannot run on DGX Spark. The plan is to add the missing pieces so the model can be rebuilt for
two Sparks, in five steps:

1. A loader that turns the trained weights into safe files and maps every tensor to the model,
   plus the speculative drafter.
2. The decoding kernels, ported to the GB10 chip.
3. The engine build and a small test export across both machines.
4. The full export and the quality and speed tests.
5. The production switch, with the current model kept as the rollback.

Status: just started. The repository holds only the project files so far; no deployment code yet.

Licence: Apache-2.0. See `NOTICE` for the projects this kit builds on.
