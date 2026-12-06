"""Default Chat/Responses thinking on, preserving explicit caller overrides."""

_DISABLED_EFFORTS = frozenset({'none', 'off'})


def apply_thinking_default(payload, default_budget=None):
    kwargs = payload.get('chat_template_kwargs')
    if kwargs is None:
        kwargs = payload['chat_template_kwargs'] = {}
    if not isinstance(kwargs, dict):
        return  # The upstream request validator owns malformed template options.
    if 'enable_thinking' in kwargs:
        thinking_enabled = kwargs.get('enable_thinking') is True
    elif kwargs.get('reasoning_effort') is not None:
        thinking_enabled = kwargs['reasoning_effort'] not in _DISABLED_EFFORTS
    else:
        reasoning = payload.get('reasoning')
        effort = reasoning.get('effort') if isinstance(reasoning, dict) else payload.get('reasoning_effort')
        thinking_enabled = effort not in _DISABLED_EFFORTS
        kwargs['enable_thinking'] = thinking_enabled
    if default_budget is not None and thinking_enabled and 'thinking_token_budget' not in payload:
        payload['thinking_token_budget'] = default_budget
