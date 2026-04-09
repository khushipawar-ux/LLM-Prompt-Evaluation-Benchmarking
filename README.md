# LLM Prompt Evaluation Benchmarking Suite

A Python framework to systematically test and compare prompt strategies across multiple LLMs.

## Features

- Run a set of evaluation prompts across OpenAI and Anthropic models.
- Compare prompt templates and model combinations.
- Score responses for accuracy, relevance, and hallucination.
- Streamlit dashboard for interactive analysis.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Set environment variables in a newly created `.env` file or your shell:

```bash
OPENAI_API_KEY=your-openai-key
ANTHROPIC_API_KEY=your-anthropic-key
```

3. Start the Streamlit app:

```bash
streamlit run streamlit_app.py
```

## Project layout

- `streamlit_app.py` - dashboard entrypoint.
- `src/llm_clients.py` - multi-LLM client wrappers.
- `src/prompt_evaluator.py` - test orchestration and scoring.
- `data/prompt_templates.json` - prompt templates to compare.
- `data/test_prompts.json` - test cases with expected answers and rubrics.
