def get_cell_type_markers(
    df,         # harmonized marker df (intended filtered to 1 dataset)
    cell_id     # cell id 
):
    return df[df["cell_id"] == cell_id]["gene_name"].to_list()
