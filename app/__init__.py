# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# APP layer - the application: the agent and the simulated tool environment it runs in
# Does: makes app/ a package - agent.py (the LangGraph loop), models.py (the four models),
#       servers.py with capabilities/, faults.py and descriptions.py (the MCP tool servers,
#       their fault injector and their rich/poor descriptions), and data/ (world rows,
#       fact sheets, templates)
# Does not: import anything from evals/ - the evaluation imports the app, never the
#       other way round (tests/test_layout.py checks this)
# Reasoning: the evaluation runs the same agent code a user would run, so there is no
#       second copy to drift. every episode starts its tool servers as
#       `python -m app.servers` subprocesses; with no code here, that start-up loads only
#       what servers.py imports, not the model, langchain or runner code.
