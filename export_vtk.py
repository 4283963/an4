import numpy as np


def _write_permeability_fields(f, grid):
    for d, name in enumerate(['permeability_x', 'permeability_y', 'permeability_z']):
        f.write(f"\nSCALARS {name} float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for val in grid.permeability[:, d]:
            f.write(f"{val}\n")


def _write_common_cell_data(f, grid):
    f.write("SCALARS pressure float 1\n")
    f.write("LOOKUP_TABLE default\n")
    for p in grid.pressure:
        f.write(f"{p}\n")
    
    f.write("\nSCALARS saturation float 1\n")
    f.write("LOOKUP_TABLE default\n")
    for s in grid.saturation:
        f.write(f"{s}\n")
    
    f.write("\nSCALARS porosity float 1\n")
    f.write("LOOKUP_TABLE default\n")
    for phi in grid.porosity:
        f.write(f"{phi}\n")
    
    _write_permeability_fields(f, grid)
    
    if hasattr(grid, 'field_data') and grid.field_data is not None:
        for field_name, field_values in grid.field_data.items():
            f.write(f"\nSCALARS {field_name} float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for val in field_values:
                f.write(f"{val}\n")


def export_structured_grid(grid, filename, field_data=None):
    nx, ny, nz = grid.get_dims()
    dx, dy, dz = grid.get_spacing()
    
    num_points = (nx + 1) * (ny + 1) * (nz + 1)
    num_cells = nx * ny * nz
    
    with open(filename, 'w') as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Reservoir Simulation Results\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_GRID\n")
        f.write(f"DIMENSIONS {nx + 1} {ny + 1} {nz + 1}\n")
        f.write(f"POINTS {num_points} float\n")
        
        for k in range(nz + 1):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    f.write(f"{i * dx} {j * dy} {k * dz}\n")
        
        f.write(f"\nCELL_DATA {num_cells}\n")
        _write_common_cell_data(f, grid)
        
        if field_data is not None:
            for field_name, field_values in field_data.items():
                f.write(f"\nSCALARS {field_name} float 1\n")
                f.write("LOOKUP_TABLE default\n")
                for val in field_values:
                    f.write(f"{val}\n")
    
    print(f"Exported to {filename}")


def export_unstructured_grid(grid, filename, field_data=None):
    nx, ny, nz = grid.get_dims()
    dx, dy, dz = grid.get_spacing()
    
    num_points = (nx + 1) * (ny + 1) * (nz + 1)
    num_cells = nx * ny * nz
    
    def point_index(i, j, k):
        return k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
    
    with open(filename, 'w') as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Reservoir Simulation Results\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {num_points} float\n")
        
        for k in range(nz + 1):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    f.write(f"{i * dx} {j * dy} {k * dz}\n")
        
        f.write(f"\nCELLS {num_cells} {num_cells * 9}\n")
        
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    p0 = point_index(i, j, k)
                    p1 = point_index(i + 1, j, k)
                    p2 = point_index(i + 1, j + 1, k)
                    p3 = point_index(i, j + 1, k)
                    p4 = point_index(i, j, k + 1)
                    p5 = point_index(i + 1, j, k + 1)
                    p6 = point_index(i + 1, j + 1, k + 1)
                    p7 = point_index(i, j + 1, k + 1)
                    f.write(f"8 {p0} {p1} {p2} {p3} {p4} {p5} {p6} {p7}\n")
        
        f.write(f"\nCELL_TYPES {num_cells}\n")
        for _ in range(num_cells):
            f.write("12\n")
        
        f.write(f"\nCELL_DATA {num_cells}\n")
        _write_common_cell_data(f, grid)
        
        if field_data is not None:
            for field_name, field_values in field_data.items():
                f.write(f"\nSCALARS {field_name} float 1\n")
                f.write("LOOKUP_TABLE default\n")
                for val in field_values:
                    f.write(f"{val}\n")
    
    print(f"Exported to {filename}")


def export_rectilinear_grid(grid, filename, field_data=None):
    nx, ny, nz = grid.get_dims()
    dx, dy, dz = grid.get_spacing()
    
    num_cells = nx * ny * nz
    
    x_coords = np.linspace(0, nx * dx, nx + 1)
    y_coords = np.linspace(0, ny * dy, ny + 1)
    z_coords = np.linspace(0, nz * dz, nz + 1)
    
    with open(filename, 'w') as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Reservoir Simulation Results\n")
        f.write("ASCII\n")
        f.write("DATASET RECTILINEAR_GRID\n")
        f.write(f"DIMENSIONS {nx + 1} {ny + 1} {nz + 1}\n")
        
        f.write(f"X_COORDINATES {nx + 1} float\n")
        for x in x_coords:
            f.write(f"{x} ")
        f.write("\n")
        
        f.write(f"Y_COORDINATES {ny + 1} float\n")
        for y in y_coords:
            f.write(f"{y} ")
        f.write("\n")
        
        f.write(f"Z_COORDINATES {nz + 1} float\n")
        for z in z_coords:
            f.write(f"{z} ")
        f.write("\n")
        
        f.write(f"\nCELL_DATA {num_cells}\n")
        _write_common_cell_data(f, grid)
        
        if field_data is not None:
            for field_name, field_values in field_data.items():
                f.write(f"\nSCALARS {field_name} float 1\n")
                f.write("LOOKUP_TABLE default\n")
                for val in field_values:
                    f.write(f"{val}\n")
    
    print(f"Exported to {filename}")


def export_vtk(grid, filename, grid_type='structured', field_data=None):
    if grid_type == 'structured':
        export_structured_grid(grid, filename, field_data)
    elif grid_type == 'unstructured':
        export_unstructured_grid(grid, filename, field_data)
    elif grid_type == 'rectilinear':
        export_rectilinear_grid(grid, filename, field_data)
    else:
        raise ValueError("grid_type must be 'structured', 'unstructured', or 'rectilinear'")
