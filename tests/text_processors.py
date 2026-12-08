"""Text processors for the tests, importable as `tests.text_processors:<name>`, as `staticlms serve` imports them."""

NOT_A_FUNCTION = 1


def add_a_word(prompt: str) -> str:
    """A preprocess whose effect shows in the tokens: one more word after the prompt."""
    return f'{prompt} w1'


def tag(prompt: str, completion: str) -> str:
    """A postprocess whose result shows what it was given."""
    return f'[{prompt}]{completion.upper()}'


def a_number(prompt: str) -> int:
    return len(prompt)


def a_length(prompt: str, completion: str) -> int:
    return len(completion)
