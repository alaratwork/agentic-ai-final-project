# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TOOL layer - registry of the built capabilities, looked up by name
# Does: maps each capability name (forecast, fx, stock, ferry, staff) to its
#       class; servers, episodes, prompts, the runner, metrics and the tests
#       all look capabilities up here
# Does not: build, serve or describe a tool - each capability's own file holds
#       its lookup and perturbation, and servers.py puts the a/b pair on a server
# Reasoning: one dict is the single list of what exists, so the server's
#       --capability choices, the episode generator and the tests cannot drift
#       apart. a task's capability tests are skipped until its class is listed
#       here, and test_capabilities imports this dict instead of keeping its own.

# imports start
from .ferry import FerryCapability
from .forecast import ForecastCapability
from .fx import FxCapability
from .staff import StaffCapability
from .stock import StockCapability
# imports end

# useful functions start

# register - every capability in app/data/world/ has a class here
CAPABILITIES = {
    "forecast": ForecastCapability,
    "fx": FxCapability,
    "stock": StockCapability,
    "ferry": FerryCapability,
    "staff": StaffCapability,
}

# useful functions end
