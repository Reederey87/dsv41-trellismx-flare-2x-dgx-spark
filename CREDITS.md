# Credits

| Project | Use in this kit | Licence |
|---|---|---|
| [WARMIND-1214 BVT33 PAIR8K DUO GB10 TP2](https://huggingface.co/aliasocracy/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2) (aliasocracy; codec by eidonix, PAIR8K and QAD by Festr with Brandon Music, steering sidecar by Joshua Cartu) | The package the recipe serves since 2026-12-31 (`gb10` branch, signed `gb10-tp2-cluster` deployment); its model card's speed and memory figures | MIT |
| [DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE) (Local Inference Lab) | The package the recipe served until 2026-12-31, kept for rollback (`gb10` branch, signed `gb10-tp2-cluster` deployment); its model card's quality and speed figures | MIT |
| [TrellisMX sub-3-bit kit](https://github.com/brandonmmusic-max/trellismx-sub3bit-engram-kit) (Brandon M. Music) | The four-rate per-expert format the previous (rollback) 2.65 bpw package builds on | no licence stated in the repository |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | The base model the package is quantized from; its tokenizer | MIT |
| NVIDIA Hyperflare inference (Flare) | Serving engine | Apache-2.0 |
| [NVIDIA Model Optimizer](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html) | Reference for quantization-aware distillation (QAD), cited in the README | Apache-2.0 |
| [WARMIND DGX Spark guide](https://github.com/jcartu/WARMIND) (Joshua Cartu) | Evidence for the 10 GiB zero-swap memory reserve | see repository |
| [SparkModelBench](https://github.com/Enntity/sparkmodelbench) (Enntity), running [RigMark](https://github.com/alexellis/rigmark) (Alex Ellis, OpenFaaS Ltd) | Speed comparison with the publisher's run, cited in the README; run as a tool, no code copied | AGPL-3.0-only (SparkModelBench), MIT (RigMark) |
| [eidonix PRQ 1214 Flare package](https://huggingface.co/eidonix/DeepSeek-V4.1-Flash-1214-PRQ-TP2-FLARE) | Reference DGX Spark measurements | see model card |
