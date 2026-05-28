import numpy as np


class Grid3D:
    def __init__(self, nx, ny, nz, dx=1.0, dy=1.0, dz=1.0):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.num_cells = nx * ny * nz
        
        self.centers = self._compute_cell_centers()
        self.volumes = np.ones(self.num_cells) * dx * dy * dz
        
        self.porosity = np.ones(self.num_cells) * 0.3
        self.permeability = np.ones((self.num_cells, 3)) * 1e-12
        self.pressure = np.zeros(self.num_cells)
        self.saturation = np.ones(self.num_cells) * 0.2
    
    def _compute_cell_centers(self):
        centers = np.zeros((self.num_cells, 3))
        idx = 0
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    centers[idx] = [
                        (i + 0.5) * self.dx,
                        (j + 0.5) * self.dy,
                        (k + 0.5) * self.dz
                    ]
                    idx += 1
        return centers
    
    def get_cell_index(self, i, j, k):
        return k * self.nx * self.ny + j * self.nx + i
    
    def get_cell_ijk(self, idx):
        k = idx // (self.nx * self.ny)
        remainder = idx % (self.nx * self.ny)
        j = remainder // self.nx
        i = remainder % self.nx
        return i, j, k
    
    def get_neighbors(self, idx):
        i, j, k = self.get_cell_ijk(idx)
        neighbors = []
        
        if i > 0:
            neighbors.append(self.get_cell_index(i - 1, j, k))
        if i < self.nx - 1:
            neighbors.append(self.get_cell_index(i + 1, j, k))
        if j > 0:
            neighbors.append(self.get_cell_index(i, j - 1, k))
        if j < self.ny - 1:
            neighbors.append(self.get_cell_index(i, j + 1, k))
        if k > 0:
            neighbors.append(self.get_cell_index(i, j, k - 1))
        if k < self.nz - 1:
            neighbors.append(self.get_cell_index(i, j, k + 1))
        
        return neighbors
    
    def get_face_area(self, direction):
        if direction in ['x', 'X']:
            return self.dy * self.dz
        elif direction in ['y', 'Y']:
            return self.dx * self.dz
        elif direction in ['z', 'Z']:
            return self.dx * self.dy
        else:
            raise ValueError("Direction must be 'x', 'y', or 'z'")
    
    def set_homogeneous_properties(self, porosity=0.3, permeability=1e-12):
        self.porosity[:] = porosity
        if isinstance(permeability, (list, tuple, np.ndarray)) and len(permeability) == 3:
            self.permeability[:, 0] = permeability[0]
            self.permeability[:, 1] = permeability[1]
            self.permeability[:, 2] = permeability[2]
        else:
            self.permeability[:] = permeability
    
    def set_anisotropic_permeability(self, kx, ky, kz):
        self.permeability[:, 0] = kx
        self.permeability[:, 1] = ky
        self.permeability[:, 2] = kz
    
    def set_layer_anisotropic_permeability(self, layer_k, kx, ky, kz):
        for j in range(self.ny):
            for i in range(self.nx):
                idx = self.get_cell_index(i, j, layer_k)
                self.permeability[idx, 0] = kx
                self.permeability[idx, 1] = ky
                self.permeability[idx, 2] = kz
    
    def set_property_layer(self, layer_k, property_name, value):
        for j in range(self.ny):
            for i in range(self.nx):
                idx = self.get_cell_index(i, j, layer_k)
                if property_name == 'permeability':
                    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 3:
                        self.permeability[idx, :] = value
                    else:
                        self.permeability[idx, :] = value
                elif hasattr(self, property_name):
                    getattr(self, property_name)[idx] = value
                else:
                    raise AttributeError(f"Property {property_name} not found")
    
    def get_dims(self):
        return self.nx, self.ny, self.nz
    
    def get_spacing(self):
        return self.dx, self.dy, self.dz
