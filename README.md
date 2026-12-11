# DSPy LinkedIn Content Optimizer

A DSPy CLI and module package for optimizing LinkedIn style analysis and content transformation prompts, then writing the resulting prompts into a Flutter/Dart app.

```mermaid
flowchart LR
    Examples["Examples JSON"] --> Optimize["optimize (MIPROv2 + metrics.py)"]
    Optimize --> Prompts["optimized_prompts.json"]
    Prompts --> Apply["apply (--app-path)"]
    Apply --> Dart["Flutter/Dart target file"]
```

## Installation

Requires Python `>=3.11`.

```bash
pip install -e .
```

`configure_lm()` loads `.env` via `python-dotenv` and checks API keys in order:

1. `GEMINI_API_KEY` (`openai/gemini-1.5-flash` via Google's OpenAI-compatible endpoint)
2. `OPENAI_API_KEY` (`openai/gpt-4o-mini`, `max_requests_per_minute=15`)

If neither is set, it falls back to `dspy.LM()`.

```env
GEMINI_API_KEY=your_gemini_api_key
# or
OPENAI_API_KEY=your_openai_api_key
```

## Usage

Run via the installed `dspy-optimizer` entry point (or `python -m dspy_optimizer.cli`).

`optimize` runs DSPy `MIPROv2` over `LinkedInStyleAnalyzer` and `LinkedInContentTransformer` using the rule-based heuristic metrics in `dspy_optimizer/utils/metrics.py` (`linkedin_style_metric` and `linkedin_content_metric`), exporting `optimized_prompts.json`. (`ArticleQualityEvaluator` is part of `LinkedInArticlePipeline` in `modules.py` and is not run by `optimize`.)

```bash
dspy-optimizer optimize \
  --examples linkedin_examples.json \
  --output ./output \
  --trials 5 \
  --candidates 5 \
  --demos 3
```

`optimize` options:
- `--examples`, `-e`: Path to examples JSON (defaults to `linkedin_examples.json`)
- `--output`, `-o`: Directory for saved models and `optimized_prompts.json` (default: `./output`)
- `--trials`, `-t`: Number of MIPROv2 optimization trials (default: `5`)
- `--candidates`, `-c`: Number of prompt candidates (default: `5`)
- `--demos`, `-d`: Maximum bootstrapped demonstrations (default: `3`)

`apply` updates the first existing file among four hardcoded Flutter/Dart paths under `--app-path`:
- `lib/linkedin_post.dart`
- `lib/social_media_content.dart`
- `lib/src/linkedin_post.dart`
- `lib/src/social_media_content.dart`

When all four marker comments are present, `apply` replaces the text between `// DSPY_ANALYZER_PROMPT_START` / `// DSPY_ANALYZER_PROMPT_END` and `// DSPY_TRANSFORMER_PROMPT_START` / `// DSPY_TRANSFORMER_PROMPT_END`. Otherwise, it falls back to exact string replacement of `"You are an AI that analyzes LinkedIn posts."` and `"Transform the content into an engaging LinkedIn post."`.

```bash
dspy-optimizer apply \
  --app-path /path/to/flutter_app \
  --prompts ./output/optimized_prompts.json \
  --dry-run
```

`apply` options:
- `--app-path`, `-a`: Path to the app root directory (prompted interactively if omitted)
- `--prompts`, `-p`: Path to optimized prompts JSON (default: `output/optimized_prompts.json`)
- `--dry-run`, `-d`: Preview without writing changes

## Example

`LinkedInArticlePipeline` runs `LinkedInStyleAnalyzer`, `LinkedInContentTransformer`, and `ArticleQualityEvaluator` sequentially in Python:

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
# Returns dict keys:
# "style_characteristics", "linkedin_article", "quality_score", "feedback"
```

## Verification

Run the offline unit tests (`dspy_optimizer/tests`, configured in `pyproject.toml`):

```bash
pytest
```

## Project Structure

- `dspy_optimizer/`
  - `cli.py`: `dspy-optimizer` CLI (`optimize` and `apply`)
  - `core/`
    - `modules.py`: DSPy signatures and modules (`LinkedInStyleAnalyzer`, `LinkedInContentTransformer`, `ArticleQualityEvaluator`, `LinkedInArticlePipeline`, and generic style modules)
    - `optimizer.py`: LM configuration, `MIPROv2` optimization, and prompt extraction
  - `utils/`
    - `data.py`: Example loading and 70/30 train/test splitting
    - `metrics.py`: Heuristic metrics (`linkedin_style_metric`, `linkedin_content_metric`, `linkedin_quality_metric`)
  - `tests/`: Unit tests (`test_data.py`, `test_metrics.py`, `conftest.py`)
  - `data_dir/examples.json`: Additional style transfer examples
- `linkedin_examples.json`: Default LinkedIn training examples
- `style_examples.json`: Generic style transfer examples
- `test_examples.json`: Sample style transfer subset
- `pyproject.toml`, `setup.py`, `requirements.txt`, `LICENSE`: Packaging and license metadata

## License

MIT — see [LICENSE](LICENSE).
