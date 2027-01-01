# privacy-engine
An experimental on-device privacy engine for AI assistants, combining lightweight PII detection, persistent entity management, and reversible pseudonymization.

## Test the V1.2 detector

**[中文部署与测试规范](docs/v1.2-testing.md)** · [Model and data sources](research/v1/preview/NOTICE.md)

The Python preview runs on CPU with bundled weights. Use fictional input only.
It detects seven types of PII and can miss sensitive text. It provides no
automatic protection for messages sent to another service.

With a Python 3.12 virtual environment active, run the following from the repository root.

```sh
cd research/v1
python -m pip install -r requirements.txt
python preview.py --check
python preview.py --daily --report local/daily.json
```

The first check compares predictions on 90 authored examples. The second
scores 5,000 synthetic messages. For a separate cross-source test, download
four pinned public test files once and evaluate 4,119 messages locally.

```sh
python prepare_pressure.py --download
python preview.py --pressure --report local/pressure.json
```

Share only the aggregate JSON reports. A `PASS` means the predictions match
the reference run, including its mistakes. Run `python preview.py` for
interactive testing. See the [guide](docs/v1.2-testing.md) for expected
scores, new test cases and the optional extended character lookup.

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
