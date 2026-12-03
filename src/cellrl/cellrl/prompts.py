import textwrap



def create_cell_type_prompt(
    markers: list[str], #list of length 1 containing marker list
    tissue: str,
    species: str,
    no_think: bool = False,
    ):
    """
    Build a cell type annotation prompt.

    Parameters
    ----------
    markers     : list of lists of gene symbols
    tissue      : tissue label used in the opening sentence. 
    species     : species label (empty string omits it)
    no_think    : whether to wrap with <|no_think|> tags
    """

    if len(markers) > 1:
        raise ValueError("Only provide a list of length 1 containing the marker list for simple prompt.")

    # conditional text
    if no_think:
        no_think = "<|no_think|>"
    else:
        no_think = ""

    species_str = f"{species} " if species else ""

    # format markers into comma-separated rows
    markers_text = "\n".join(
        f"{', '.join(marker_set)}\n"
        for marker_set in markers
    )

    # prompt 
    messages = [
        {
            "content": textwrap.dedent(
                f"""
                {no_think}
                Given the following {len(markers[0])} marker genes upregulated in a group of cells from a single-cell transcriptomics experiment in {species_str}{tissue} tissue, identify the most likely cell type.

                Genes: {markers_text}

                Rules:
                - Do not include alternatives
                - Be concise. You must keep your reasoning below 5 sentences.
                - When possible, select the most specific applicable Cell Ontology term.
                - Return only cell types found in the Cell Ontology (CL) database

                Respond in exactly this format:
                Reasoning: <your reasoning>
                Cell type: <cell ontology name>
                {no_think}
                """
            ).strip(),
            "role": "user"
        }
    ]

    return messages
