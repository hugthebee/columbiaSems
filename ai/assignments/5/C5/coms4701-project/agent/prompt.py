"""
COMS 4701 Coding 5: the system prompt.

The scripted model in the tests ignores this text, so it does not change
your score. A REAL model reads it before every conversation, so it changes
what the agent does in live mode (run_live.py).

The prompt below is a plain baseline: the store rules and nothing else. The
handout (Section IX) shows how well it does and asks you to improve it.
Edit EXTRA_INSTRUCTIONS only.
"""

from harness.retail_env import DOMAIN_POLICY

EXTRA_INSTRUCTIONS = """
"""

SYSTEM_PROMPT = DOMAIN_POLICY + EXTRA_INSTRUCTIONS
