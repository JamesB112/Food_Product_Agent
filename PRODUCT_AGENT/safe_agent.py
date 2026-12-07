# safe_agent.py
class SafeAgentWrapper:
    """
    Wraps a Google ADK agent to ensure outputs are dicts.
    Prevents 'str' object has no attribute 'model_copy' errors.
    """
    def __init__(self, agent):
        self.agent = agent

    def __call__(self, prompt: str):
        result = self.agent(prompt)
        # Wrap plain strings in a dict
        if isinstance(result, str):
            return {"text": result}
        return result
