# data/tokenizer — 兜底词表 / Fallback tokenizer

Git 不跟踪 `tokenizer.json`。Windows 和 Linux 的 CI 发行包都带有 [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) 的官方词表，固定提交 `812d96e10a0dd82b69d749e68693698cf6c36daa`，SHA-256 `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`。许可见 [Qwen Community License 1.0](../../refusal/LICENSE)。本机自行提供的词表须与模型匹配，适用其来源的许可。

`tokenizer.json` is not tracked in Git. Both Windows and Linux CI packages ship the official tokenizer from the pinned Qwen model revision above under [Qwen Community License 1.0](../../refusal/LICENSE). A manually supplied tokenizer must match the model and retains its source terms.

API 先尝试 `--tokenizer`（若指定）或 `service.conf` 中的 `TOKENIZER_DIR`；GGUF 模式还能从模型元数据回退读取词表。未显式传 `--tokenizer` 时，才会再尝试这里的 `data/tokenizer`。词表未加载时，API 控制台可用，推理接口返回 503。启动器可能在启动前另行检查配置的词表路径。

The API first tries `--tokenizer` if set, otherwise `TOKENIZER_DIR` from `service.conf`. GGUF mode can fall back to the model's embedded tokenizer. The API only tries this directory if `--tokenizer` was not supplied. If no tokenizer loads, the console still works but inference returns 503. Launchers may separately validate the configured path before startup.

从源码构建时可把匹配的词表放到配置目录；需要复现随包兜底文件时，用下面的固定版本。 / For a source build, put a matching tokenizer in the configured directory. To reproduce the CI fallback file, fetch the pinned version:

```sh
curl -fL -o data/tokenizer/tokenizer.json \
  https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/tokenizer.json
```

[第三方来源与分发清单 / Third-party provenance and distribution](../../docs/THIRD-PARTY.md#assets)
