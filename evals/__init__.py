# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# EVALS layer - the evaluation suite that tests the app
# Does: makes evals/ a package - episodes.py (conditions, tasks and episode specs),
#       prompts.py and prefill.py (what each episode starts with), runner.py (one episode
#       end to end), grader.py (the FINAL-line check), logger.py, cache.py, budget.py,
#       metrics.py, and data/ (conditions.yaml, tasks.yaml)
# Does not: hold any agent or tool code - it imports those from app/
# Reasoning: running and scoring stay apart. run_eval.py saves one record per episode;
#       score_eval.py re-grades the saved replies and computes every metric with no
#       model calls, so a grader or metric fix is rescored in seconds.
