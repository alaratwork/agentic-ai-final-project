# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# RUNNER layer - marks harness/ as a python package; nothing else lives here
# Does: makes harness/ a regular package, so the scripts, the tests and the
#       tool-server subprocesses can import harness.<module>
# Does not: import or re-export anything - each caller imports the module it needs
# Reasoning: every episode starts its tool servers as `python -m harness.servers`
#       subprocesses. with no code here, that start-up loads only what
#       servers.py imports, not the model, langchain or runner code.
