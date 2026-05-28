import numpy as np
from grid_mesh import Grid3D
from solver import DarcySolver
from export_vtk import export_vtk


def main():
    print("=" * 60)
    print("地下渗流模拟工具 - 主程序示例（各向异性渗透率）")
    print("=" * 60)
    
    print("\n1. 创建三维网格...")
    nx, ny, nz = 20, 20, 10
    dx, dy, dz = 5.0, 5.0, 2.0
    grid = Grid3D(nx, ny, nz, dx, dy, dz)
    print(f"   网格尺寸: {nx} x {ny} x {nz} = {grid.num_cells} 个网格")
    print(f"   网格间距: dx={dx}m, dy={dy}m, dz={dz}m")
    
    print("\n2. 设置储层岩石属性（各向异性渗透率）...")
    kx, ky, kz = 1e-13, 5e-14, 1e-14
    grid.set_homogeneous_properties(porosity=0.25, permeability=[kx, ky, kz])
    print(f"   基础渗透率: Kx={kx:.1e}, Ky={ky:.1e}, Kz={kz:.1e} m²")
    print(f"   各向异性比: Kx:Ky:Kz = {kx/kx:.0f}:{ky/kx:.0f}:{kz/kx:.0f}")
    
    for k in range(3, 6):
        grid.set_layer_anisotropic_permeability(k, kx=5e-13, ky=2e-13, kz=5e-14)
    print(f"   中间层(3-5层)渗透率: Kx=5e-13, Ky=2e-13, Kz=5e-14 m²")
    
    print("\n3. 初始化流体属性和边界条件...")
    solver = DarcySolver(grid, mu=1e-3)
    
    inlet_idx = grid.get_cell_index(0, ny // 2, nz // 2)
    solver.set_dirichlet_bc(inlet_idx, 10e6)
    print(f"   注水井位置: (0, {ny//2}, {nz//2}), 压力: 10 MPa")
    
    outlet_idx = grid.get_cell_index(nx - 1, ny // 2, nz // 2)
    solver.set_dirichlet_bc(outlet_idx, 1e6)
    print(f"   生产井位置: ({nx-1}, {ny//2}, {nz//2}), 压力: 1 MPa")
    
    grid.saturation[:] = 0.1
    grid.saturation[inlet_idx] = 0.9
    print("   初始含水饱和度: 0.1, 注水井处: 0.9")
    
    print("\n4. 求解稳态压力场...")
    pressure = solver.solve_pressure()
    print(f"   压力范围: {np.min(pressure)/1e6:.2f} - {np.max(pressure)/1e6:.2f} MPa")
    
    print("\n5. 计算渗流速度场...")
    velocity = solver.compute_velocity()
    vel_magnitude = np.linalg.norm(velocity, axis=1)
    print(f"   速度范围: {np.min(vel_magnitude):.2e} - {np.max(vel_magnitude):.2e} m/s")
    print(f"   X方向平均速度: {np.mean(np.abs(velocity[:, 0])):.2e} m/s")
    print(f"   Y方向平均速度: {np.mean(np.abs(velocity[:, 1])):.2e} m/s")
    print(f"   Z方向平均速度: {np.mean(np.abs(velocity[:, 2])):.2e} m/s")
    
    print("\n6. 进行瞬态饱和度模拟...")
    total_time = 100 * 86400
    dt = 5 * 86400
    output_interval = 5
    
    results = solver.solve_transient(total_time, dt, output_interval)
    print(f"   模拟时间: {total_time/86400:.0f} 天, 时间步长: {dt/86400:.0f} 天")
    print(f"   输出了 {len(results)} 个时间步的结果")
    
    final_sat = results[-1]['saturation']
    print(f"   最终饱和度范围: {np.min(final_sat):.3f} - {np.max(final_sat):.3f}")
    
    print("\n7. 导出VTK结果文件...")
    field_data = {
        'velocity_magnitude': vel_magnitude,
        'velocity_x': velocity[:, 0],
        'velocity_y': velocity[:, 1],
        'velocity_z': velocity[:, 2]
    }
    
    export_vtk(grid, 'simulation_result.vtk', grid_type='structured', field_data=field_data)
    export_vtk(grid, 'simulation_result_rectilinear.vtk', grid_type='rectilinear', field_data=field_data)
    
    print("\n" + "=" * 60)
    print("模拟完成! 生成的文件:")
    print("  - simulation_result.vtk (结构化网格)")
    print("  - simulation_result_rectilinear.vtk (直角坐标网格)")
    print("=" * 60)
    
    print("\n结果统计:")
    print(f"  平均压力: {np.mean(pressure)/1e6:.2f} MPa")
    print(f"  平均饱和度: {np.mean(final_sat):.3f}")
    print(f"  平均速度: {np.mean(vel_magnitude):.2e} m/s")


def simple_example():
    print("\n" + "=" * 60)
    print("简单示例: 各向异性 vs 各向同性对比")
    print("=" * 60)
    
    print("\n--- 各向同性模拟 ---")
    grid_iso = Grid3D(10, 10, 5, dx=1.0, dy=1.0, dz=1.0)
    grid_iso.set_homogeneous_properties(0.3, 1e-12)
    
    solver_iso = DarcySolver(grid_iso, mu=1e-3)
    solver_iso.set_dirichlet_bc(grid_iso.get_cell_index(0, 5, 2), 5e6)
    solver_iso.set_dirichlet_bc(grid_iso.get_cell_index(9, 5, 2), 1e6)
    
    solver_iso.solve_pressure()
    vel_iso = solver_iso.compute_velocity()
    print(f"  平均速度: {np.mean(np.linalg.norm(vel_iso, axis=1)):.2e} m/s")
    
    print("\n--- 各向异性模拟 (Kx=1e-12, Ky=5e-13, Kz=1e-13) ---")
    grid_aniso = Grid3D(10, 10, 5, dx=1.0, dy=1.0, dz=1.0)
    grid_aniso.set_anisotropic_permeability(kx=1e-12, ky=5e-13, kz=1e-13)
    grid_aniso.porosity[:] = 0.3
    
    solver_aniso = DarcySolver(grid_aniso, mu=1e-3)
    solver_aniso.set_dirichlet_bc(grid_aniso.get_cell_index(0, 5, 2), 5e6)
    solver_aniso.set_dirichlet_bc(grid_aniso.get_cell_index(9, 5, 2), 1e6)
    
    solver_aniso.solve_pressure()
    vel_aniso = solver_aniso.compute_velocity()
    print(f"  平均速度: {np.mean(np.linalg.norm(vel_aniso, axis=1)):.2e} m/s")
    print(f"  X方向平均: {np.mean(np.abs(vel_aniso[:, 0])):.2e} m/s")
    print(f"  Y方向平均: {np.mean(np.abs(vel_aniso[:, 1])):.2e} m/s")
    print(f"  Z方向平均: {np.mean(np.abs(vel_aniso[:, 2])):.2e} m/s")
    
    export_vtk(grid_aniso, 'simple_anisotropic.vtk', 'structured')
    print("  简单示例完成! 生成 simple_anisotropic.vtk")


if __name__ == "__main__":
    main()
    simple_example()
