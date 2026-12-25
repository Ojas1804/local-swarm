def sort_dict_list(dicts, key):
    """Sorts a list of dictionaries by the specified key.

    Args:
        dicts (list): A list of dictionaries.
        key (str): The key to sort by.

    Returns:
        list: A new list of dictionaries sorted by the given key.
    """
    return sorted(dicts, key=lambda x: x[key])