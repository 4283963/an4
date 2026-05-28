import numpy as np
import warnings
from scipy.sparse import lil_matrix, csr_matrix, diags
from scipy.sparse.linalg import spsolve, gmres, LinearOperator


class DarcySolver:
    def __init__(self, grid, mu=1e-3, regularization=1e-14, min_permeability=1e-20):
        self.grid = grid
        self.mu = mu
        self.dt = 1.0
        self.boundary_conditions = {}
        self.source_terms = np.zeros(grid.num_cells)
        self.regularization = regularization
        self.min_permeability = min_permeability
        self.use_iterative_solver = False
        self.gmres_tol = 1e-6
        self.gmres_maxiter = 1000
        self.min_diagonal = 1e-20
    
    def compute_transmissibility(self, idx1, idx2):
        i1, j1, k1_idx = self.grid.get_cell_ijk(idx1)
        i2, j2, k2_idx = self.grid.get_cell_ijk(idx2)
        
        if i1 != i2:
            direction = 0
            area = self.grid.get_face_area('x')
            dist = self.grid.dx
        elif j1 != j2:
            direction = 1
            area = self.grid.get_face_area('y')
            dist = self.grid.dy
        else:
            direction = 2
            area = self.grid.get_face_area('z')
            dist = self.grid.dz
        
        k1 = max(self.grid.permeability[idx1, direction], self.min_permeability)
        k2 = max(self.grid.permeability[idx2, direction], self.min_permeability)
        k_sum = k1 + k2
        
        if k_sum < 2 * self.min_permeability:
            warnings.warn(f"Very low permeability in {'xyz'[direction]}-direction "
                         f"between cells {idx1} and {idx2}", UserWarning)
            k_harmonic = self.min_permeability
        else:
            k_harmonic = 2 * k1 * k2 / k_sum
        
        return k_harmonic * area / (dist * self.mu)
    
    def assemble_pressure_matrix(self):
        n = self.grid.num_cells
        A = lil_matrix((n, n))
        b = np.zeros(n)
        
        dirichlet_count = sum(1 for bc in self.boundary_conditions.values() if bc[0] == 'dirichlet')
        if dirichlet_count == 0:
            warnings.warn("No Dirichlet boundary conditions set - matrix may be singular. "
                         "Adding reference pressure at cell 0.", UserWarning)
            self.set_dirichlet_bc(0, 0.0)
        
        for idx in range(n):
            neighbors = self.grid.get_neighbors(idx)
            diag = 0.0
            
            for neighbor in neighbors:
                if neighbor in self.boundary_conditions:
                    bc_type, bc_value = self.boundary_conditions[neighbor]
                    if bc_type == 'dirichlet':
                        T = self.compute_transmissibility(idx, neighbor)
                        diag += T
                        b[idx] += T * bc_value
                else:
                    T = self.compute_transmissibility(idx, neighbor)
                    A[idx, neighbor] = -T
                    diag += T
            
            A[idx, idx] = diag
            b[idx] += self.source_terms[idx]
        
        for idx, (bc_type, bc_value) in self.boundary_conditions.items():
            if bc_type == 'dirichlet':
                A[idx, :] = 0
                A[idx, idx] = 1
                b[idx] = bc_value
        
        diag = A.diagonal()
        isolated_cells = np.where(diag < self.min_diagonal)[0]
        num_isolated = len(isolated_cells)
        if num_isolated > 0:
            warnings.warn(f"Detected {num_isolated} isolated cells with near-zero diagonal. "
                         f"Applying regularization.", UserWarning)
            for idx in isolated_cells:
                if idx not in self.boundary_conditions:
                    A[idx, idx] = max(A[idx, idx], self.min_diagonal)
        
        A_csr = csr_matrix(A)
        
        if self.regularization > 0:
            diag = A_csr.diagonal()
            reg_amount = np.maximum(self.regularization * np.max(diag[np.nonzero(diag)]), 
                                   self.min_diagonal)
            reg_diag = np.where(diag < reg_amount, reg_amount - diag, 0.0)
            
            for idx in self.boundary_conditions:
                if self.boundary_conditions[idx][0] == 'dirichlet':
                    reg_diag[idx] = 0
            
            if np.sum(reg_diag) > 0:
                reg_matrix = diags(reg_diag, 0, format='csr')
                A_csr = A_csr + reg_matrix
        
        return A_csr, b
    
    def solve_pressure(self):
        A, b = self.assemble_pressure_matrix()
        
        try:
            if self.use_iterative_solver:
                pressure, info = gmres(A, b, tol=self.gmres_tol, maxiter=self.gmres_maxiter)
                if info != 0:
                    warnings.warn(f"GMRES did not converge (info={info}), falling back to direct solver", UserWarning)
                    pressure = spsolve(A, b)
            else:
                pressure = spsolve(A, b)
            
            if np.any(np.isnan(pressure)) or np.any(np.isinf(pressure)):
                raise ValueError("Solution contains NaN or Inf values")
            
        except Exception as e:
            warnings.warn(f"Direct solver failed: {str(e)}. Trying iterative solver...", UserWarning)
            try:
                M = LinearOperator(A.shape, matvec=lambda x: x / (A.diagonal() + 1e-10))
                pressure, info = gmres(A, b, M=M, tol=self.gmres_tol, maxiter=self.gmres_maxiter * 2)
                if info != 0:
                    warnings.warn(f"Iterative solver also did not converge (info={info}). "
                                 "Using least squares solution.", UserWarning)
                    AtA = A.T @ A
                    Atb = A.T @ b
                    pressure = spsolve(AtA + diags(np.ones(A.shape[0]) * 1e-8, 0), Atb)
            except Exception as e2:
                warnings.warn(f"All solvers failed: {str(e2)}. Returning zero pressure field.", UserWarning)
                pressure = np.zeros_like(b)
        
        self.grid.pressure = pressure
        return self.grid.pressure
    
    def check_matrix_condition(self, A):
        try:
            diag = A.diagonal()
            min_diag = np.min(diag[diag > 0]) if np.any(diag > 0) else 1.0
            max_diag = np.max(diag)
            condition_est = max_diag / min_diag if min_diag > 0 else float('inf')
            
            if condition_est > 1e10:
                warnings.warn(f"Matrix is ill-conditioned (est. condition number: {condition_est:.2e})", UserWarning)
            
            return condition_est
        except:
            return float('inf')
    
    def set_dirichlet_bc(self, idx, value):
        self.boundary_conditions[idx] = ('dirichlet', value)
    
    def set_neumann_bc(self, idx, value):
        self.source_terms[idx] = value
    
    def set_source(self, idx, rate):
        self.source_terms[idx] = rate
    
    def compute_velocity(self):
        n = self.grid.num_cells
        velocity = np.zeros((n, 3))
        
        for idx in range(n):
            i, j, k = self.grid.get_cell_ijk(idx)
            vx = vy = vz = 0.0
            
            if i > 0:
                left_idx = self.grid.get_cell_index(i - 1, j, k)
                T = self.compute_transmissibility(idx, left_idx)
                dp = self.grid.pressure[idx] - self.grid.pressure[left_idx]
                vx -= T * dp / self.grid.dx / 2
            
            if i < self.grid.nx - 1:
                right_idx = self.grid.get_cell_index(i + 1, j, k)
                T = self.compute_transmissibility(idx, right_idx)
                dp = self.grid.pressure[right_idx] - self.grid.pressure[idx]
                vx += T * dp / self.grid.dx / 2
            
            if j > 0:
                bottom_idx = self.grid.get_cell_index(i, j - 1, k)
                T = self.compute_transmissibility(idx, bottom_idx)
                dp = self.grid.pressure[idx] - self.grid.pressure[bottom_idx]
                vy -= T * dp / self.grid.dy / 2
            
            if j < self.grid.ny - 1:
                top_idx = self.grid.get_cell_index(i, j + 1, k)
                T = self.compute_transmissibility(idx, top_idx)
                dp = self.grid.pressure[top_idx] - self.grid.pressure[idx]
                vy += T * dp / self.grid.dy / 2
            
            if k > 0:
                back_idx = self.grid.get_cell_index(i, j, k - 1)
                T = self.compute_transmissibility(idx, back_idx)
                dp = self.grid.pressure[idx] - self.grid.pressure[back_idx]
                vz -= T * dp / self.grid.dz / 2
            
            if k < self.grid.nz - 1:
                front_idx = self.grid.get_cell_index(i, j, k + 1)
                T = self.compute_transmissibility(idx, front_idx)
                dp = self.grid.pressure[front_idx] - self.grid.pressure[idx]
                vz += T * dp / self.grid.dz / 2
            
            velocity[idx] = [vx, vy, vz]
        
        return velocity
    
    def update_saturation_explicit(self, dt):
        velocity = self.compute_velocity()
        new_saturation = self.grid.saturation.copy()
        
        for idx in range(self.grid.num_cells):
            neighbors = self.grid.get_neighbors(idx)
            flux_in = 0.0
            
            for neighbor in neighbors:
                i1, j1, k1 = self.grid.get_cell_ijk(idx)
                i2, j2, k2 = self.grid.get_cell_ijk(neighbor)
                
                if i1 < i2 or j1 < j2 or k1 < k2:
                    if i1 != i2:
                        area = self.grid.get_face_area('x')
                    elif j1 != j2:
                        area = self.grid.get_face_area('y')
                    else:
                        area = self.grid.get_face_area('z')
                    
                    dist = np.linalg.norm(self.grid.centers[neighbor] - self.grid.centers[idx])
                    if dist > 0:
                        v_dot_n = np.sum(velocity[idx] * (self.grid.centers[neighbor] - self.grid.centers[idx])) / dist
                    else:
                        v_dot_n = 0
                    
                    if v_dot_n > 0:
                        flux = v_dot_n * area * self.grid.saturation[idx]
                    else:
                        flux = v_dot_n * area * self.grid.saturation[neighbor]
                    
                    flux_in -= flux
            
            porosity = max(self.grid.porosity[idx], 1e-10)
            volume = self.grid.volumes[idx]
            denom = porosity * volume
            if denom > 1e-20:
                sat_change = dt * flux_in / denom
                new_saturation[idx] += sat_change
            else:
                warnings.warn(f"Very low porosity*volume at cell {idx}, skipping saturation update", UserWarning)
            
            new_saturation[idx] = max(0.0, min(1.0, new_saturation[idx]))
        
        self.grid.saturation = new_saturation
        return new_saturation
    
    def solve_transient(self, total_time, dt, output_interval=1):
        num_steps = int(total_time / dt)
        results = []
        
        for step in range(num_steps):
            self.solve_pressure()
            self.update_saturation_explicit(dt)
            
            if step % output_interval == 0:
                results.append({
                    'step': step,
                    'time': step * dt,
                    'pressure': self.grid.pressure.copy(),
                    'saturation': self.grid.saturation.copy()
                })
        
        return results
