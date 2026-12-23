"""Tool-using multi-agent layer (ReAct specialists + coordinator).

Each specialist (price, weather, news) is an LLM agent that runs its own ReAct loop:
it reads the task, chooses a tool, reads the tool's output, and repeats until it
files a report or its tool budget runs out. A coordinator agent reads the three
reports, can send follow-up questions back to any specialist, and takes an action
on the classifier's conformal alert (raise, keep or lower one grade).

Every tool reads the project's local datasets and only returns data dated on or
before the week being judged (point-in-time), so backtests cannot see the future.
"""
