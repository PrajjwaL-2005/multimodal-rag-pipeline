# Sample Q&A

> **Not yet generated.** This file is meant to hold real output from `synthetic_questions.txt`
> run through the live pipeline, not hand-written examples. Generate it with:
>
> ```bash
> python -m src.cli ingest docs/attention-is-all-you-need.pdf
> python -m src.cli eval synthetic_questions.txt --markdown results/sample_qa.md
> ```
>
> That overwrites this file with each question, the model's cited answer, and its
> sources (page number + chunk hash) - see `src/eval.py:to_markdown`. Commit the
> result so the README's eval table and this file both reflect an actual run.
