# datagen

Synthetic data for evals and test fixtures, generated with a local model: question/answer sets
for retrieval evals, agent tasks for [hrn-evals](https://github.com/cristiangirlea/hrn-evals),
and structured records (invoices, job postings) for application tests.

It calls a model through any OpenAI-compatible endpoint (served locally by
[inference](https://github.com/cristiangirlea/inference)) and uses
[php-python-ai-bridge](https://github.com/cristiangirlea/php-python-ai-bridge) for embeddings,
reranking and redaction. Every model call is cached by content hash, so runs are restartable and
reproducible.

Nothing is built yet. [PLAN.md](PLAN.md) is the work queue.
