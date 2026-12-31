# privacy-engine
An experimental on-device privacy engine for AI assistants, combining lightweight PII detection, persistent entity management, and reversible pseudonymization.
## Project Background
Privacy Engine is an independent experimental research
project inspired by the privacy requirements of
[Local Helper](https://github.com/shabi640/local-helper).

It explores lightweight multilingual PII detection,
persistent entity management, and reversible
pseudonymization for local-first AI assistants.

The project is designed as a standalone, model-agnostic
component that can be integrated into different AI systems.

## Research Roadmap

The [PII detection roadmap](docs/research-roadmap.md) starts with a
character-level BiLSTM–CRF and tests whether a convolutional layer can
improve entity boundaries in conversational Chinese and English.

## License

[MIT + No Capture License (MITNC-1.1)](LICENSE)
