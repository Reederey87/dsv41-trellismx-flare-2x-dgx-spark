# Credits

| Project | Use in this kit | Licence |
|---|---|---|
| [TrellisMX-v2](https://github.com/brandonmmusic-max/TrellisMX-v2) | NPK2 codec contract, QAD writer layout, drafter training code (read as reference) | Apache-2.0 |
| [DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare](https://huggingface.co/brandonmusic/DeepSeek-V4.1-Flash-1214-TrellisMX-v2-Flare) | Trained rank files, lock, manifest, adapter bank | MIT |
| [DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE) (Local Inference Lab) | The package the production recipe serves (`gb10` branch, signed `gb10-tp2-cluster` deployment); its model card's quality and speed figures | MIT |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Base model weights for tensors the trained files do not override | MIT |
| NVIDIA Hyperflare inference (Flare) | Serving and export engine | Apache-2.0 |
| NVIDIA Hyperflare recipes | DeepSeek-V4.1 recipe; the overlay installs into it | Apache-2.0 |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Kernels used by Flare | Apache-2.0 |
| [vLLM](https://github.com/vllm-project/vllm) | Read-only reference for weight names and the drafter | Apache-2.0 |
| [NVIDIA Model Optimizer](https://nvidia.github.io/Model-Optimizer/guides/quantization_aware_training_and_distillation.html) | Reference for quantization-aware distillation (QAD), cited in the README | Apache-2.0 |
| [WARMIND DGX Spark guide](https://github.com/jcartu/WARMIND) (Joshua Cartu) | Evidence for the 10 GiB zero-swap memory reserve | see repository |
| [SparkModelBench](https://github.com/Enntity/sparkmodelbench) (Enntity), running [RigMark](https://github.com/alexellis/rigmark) (Alex Ellis, OpenFaaS Ltd) | Speed comparison with the publisher's run, cited in the README; run as a tool, no code copied | AGPL-3.0-only (SparkModelBench), MIT (RigMark) |
| [eidonix PRQ 1214 Flare package](https://huggingface.co/eidonix/DeepSeek-V4.1-Flash-1214-PRQ-TP2-FLARE) | Reference DGX Spark measurements | see model card |
