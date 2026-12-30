"""This generator makes adults only. The one place that says so; every step that makes a body, a face or a skin asks it."""
ADULT = 18
YOUNGEST_MACRO = 0.354            # 18 years on MakeHuman's scale, where 0.1875 is ten and 0.5 is twenty-five


def check(cid, spec):
    """Stop at an entry of human-characters.json that is not an adult."""
    if spec.get('form') or spec.get('macro', {}).get('age', 1) < YOUNGEST_MACRO:
        raise SystemExit(f'{cid}: this generator makes adults only')
