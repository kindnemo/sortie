def candidates(tree, top_category):
    """
    Returns [(subcategory_name, [prompts])] for one top-level branch of the tree.

    Args:
        tree (CategoryNode): the root of the category tree.
        top_category (str): the branch to read, e.g. "Images" or "Documents".
    Returns:
        list: empty if the branch doesn't exist or has no subcategories with prompts.
    """
    branch = tree.children.get(top_category)
    if branch is None:
        return []
    return [(c.name, c.prompts) for c in branch.children.values() if c.prompts]


