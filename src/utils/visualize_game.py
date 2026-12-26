"""CLI game visualization tool"""

SEPARATOR = "------------------------------------"

def print_grid(grid):
    """Print a grid between two separators"""
    print("\n")
    print(SEPARATOR)
    for row in grid:
        print("\t".join(map(str, row)))
    print(SEPARATOR)
    print("\n")

def save_grid_to_file(grid, file_path):
    """Append a grid to a file"""
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write("\n")
        f.write(SEPARATOR)
        for row in grid:
            f.write("\n")
            f.write(" ".join(map(str, row)))

        f.write("\n" + SEPARATOR)
        f.write("\n")
