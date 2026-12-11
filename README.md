# DSPy LinkedIn Content Optimizer

A DSPy CLI and module package for optimizing LinkedIn style analysis and content transformation prompts, then writing the resulting prompts into a Flutter/Dart app.

## Installation

Requires Python `>=3.11`:

```bash
pip install -e .
```

Set `GEMINI_API_KEY` or `OPENAI_API_KEY` in the environment or a `.env` file (`GEMINI_API_KEY` takes precedence when both are set).

## Usage

Run via `dspy-optimizer` (or `python -m dspy_optimizer.cli`):

```bash
dspy-optimizer optimize
dspy-optimizer apply --app-path /path/to/app
```

`optimize` runs DSPy `MIPROv2` over `LinkedInStyleAnalyzer` and `LinkedInContentTransformer` using rule-based metrics (`dspy_optimizer/utils/metrics.py`), writing `optimized_prompts.json` to the output directory.

`apply` looks for `linkedin_post.dart` or `social_media_content.dart` under `lib/` or `lib/src/` in `--app-path` and updates the `// DSPY_ANALYZER_PROMPT_START..END` and `// DSPY_TRANSFORMER_PROMPT_START..END` regions (falling back to placeholder string replacement when markers are absent).

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| `optimize` | `--examples`, `-e` | `linkedin_examples.json` | Training examples JSON path |
| `optimize` | `--output`, `-o` | `./output` | Directory for saved models and `optimized_prompts.json` |
| `optimize` | `--trials`, `-t` | `5` | MIPROv2 optimization trials |
| `optimize` | `--candidates`, `-c` | `5` | Prompt candidates |
| `optimize` | `--demos`, `-d` | `3` | Max bootstrapped demonstrations |
| `apply` | `--app-path`, `-a` | prompted | Target app root directory |
| `apply` | `--prompts`, `-p` | `output/optimized_prompts.json` | Optimized prompts JSON path |
| `apply` | `--dry-run`, `-d` | `false` | Preview changes without writing files |

## Example

`LinkedInArticlePipeline` runs `LinkedInStyleAnalyzer`, `LinkedInContentTransformer`, and `ArticleQualityEvaluator` in Python:

```python
import dspy
from dspy_optimizer.core.modules import LinkedInArticlePipeline
from dspy_optimizer.core.optimizer import configure_lm

dspy.settings.configure(lm=configure_lm())

pipeline = LinkedInArticlePipeline()
result = pipeline(
    sample_post="Remote teams ship faster when updates are written down.",
    content_to_transform=(
        "Our survey of 500 remote workers found they complete 22% more tasks "
        "but spend 3.2 hours daily on communication tools."
    ),
)
# Keys: "style_characteristics", "linkedin_article", "quality_score", "feedback"
```

## Tests

```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
