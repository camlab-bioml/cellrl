import re
import pronto


def extract_cell_type(completion: str, cell_type_regex: str = r"cell type:\s*(.+)") -> str:
    """Extract the cell type string from a model completion.

    Looks for a cell type field using cell_type_regex (case-insensitive) and
    returns the first capture group. Falls back to the full completion string
    if the pattern is not found, so plain cell-name strings still work.
    """
    match = re.search(cell_type_regex, completion, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return completion.strip()


def get_cl_id(name, cl):

    # common cell type cleaning
    def clean_name(name):
        # lower case and remove whitespace
        out = name.lower().strip()
        # strip terminal s
        if out.endswith("s"):
            out = out[:-1]
        return out

    # database of term to ids
    name_to_term = {
        clean_name(term.name): {"id": term.id, "name": term.name}
        for term in cl.terms()
        if term.name
        }

    # get id
    term = name_to_term.get(clean_name(name))
    return term["id"] if term else None
