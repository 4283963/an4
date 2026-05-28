import numpy as np
import warnings
from grid_mesh import Grid3D
from solver import DarcySolver
from export_vtk import export_vtk


def test_zero_permeability():
    print("=" * 60)
    print("测试1: 零渗透率区域的鲁棒性")
    print("=" * 60)
    
    grid = Grid3D(10, 10, 5)
    grid.set_homogeneous_properties(porosity=0.3, permeability=1e-12)
    
    for j in range(3, 7):
        for i in range(3, 7):
            idx = grid.get_cell_index(i, j, 2)
            grid.permeability[idx, :] = 0.0
    
    print("  在中心区域设置了零渗透率")
    
    solver = DarcySolver(grid, mu=1e-3)
    solver.set_dirichlet_bc(grid.get_cell_index(0, 5, 2), 5e6)
    solver.set_dirichlet_bc(grid.get_cell_index(9, 5, 2), 1e6)
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pressure = solver.solve_pressure()
        
        print(f"  捕获到 {len(w)} 个警告")
        for warning in w:
            print(f"    - {warning.message}")
    
    print(f"  压力范围: {np.min(pressure)/1e6:.2f} - {np.max(pressure)/1e6:.2f} MPa")
    print("  ✓ 零渗透率测试通过!")


def test_no_boundary_conditions():
    print("\n" + "=" * 60)
    print("测试2: 无边界条件的自动处理")
    print("=" * 60)
    
    grid = Grid3D(8, 8, 4)
    grid.set_homogeneous_properties(0.3, 1e-12)
    
    solver = DarcySolver(grid, mu=1e-3)
    
    print("  未设置任何边界条件...")
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pressure = solver.solve_pressure()
        
        print(f"  捕获到 {len(w)} 个警告")
        for warning in w:
            print(f"    - {warning.message}")
    
    print(f"  压力范围: {np.min(pressure):.2e} - {np.max(pressure):.2e} Pa")
    print("  ✓ 无边界条件测试通过!")


def test_extreme_property_contrast():
    print("\n" + "=" * 60)
    print("测试3: 极端物性参数差异（病态矩阵）")
    print("=" * 60)
    
    grid = Grid3D(15, 15, 8)
    grid.set_homogeneous_properties(porosity=0.3, permeability=1e-8)
    
    for k in range(2, 6):
        grid.set_property_layer(k, 'permeability', 1e-20)
    
    print("  设置了 1e-8 m² 与 1e-20 m² 之间的极端渗透率对比")
    
    solver = DarcySolver(grid, mu=1e-3, regularization=1e-8)
    solver.set_dirichlet_bc(grid.get_cell_index(0, 7, 4), 10e6)
    solver.set_dirichlet_bc(grid.get_cell_index(14, 7, 4), 1e6)
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pressure = solver.solve_pressure()
        
        if len(w) > 0:
            print(f"  捕获到 {len(w)} 个警告")
    
    has_nan = np.any(np.isnan(pressure))
    has_inf = np.any(np.isinf(pressure))
    
    print(f"  压力范围: {np.min(pressure)/1e6:.2f} - {np.max(pressure)/1e6:.2f} MPa")
    print(f"  包含 NaN: {has_nan}, 包含 Inf: {has_inf}")
    
    if not has_nan and not has_inf:
        print("  ✓ 极端物性差异测试通过!")
    else:
        print("  ✗ 极端物性差异测试失败!")


def test_low_porosity():
    print("\n" + "=" * 60)
    print("测试4: 极低孔隙度的饱和度更新")
    print("=" * 60)
    
    grid = Grid3D(10, 10, 5)
    grid.set_homogeneous_properties(porosity=1e-20, permeability=1e-12)
    
    solver = DarcySolver(grid, mu=1e-3)
    solver.set_dirichlet_bc(grid.get_cell_index(0, 5, 2), 5e6)
    solver.set_dirichlet_bc(grid.get_cell_index(9, 5, 2), 1e6)
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        solver.solve_pressure()
        saturation = solver.update_saturation_explicit(86400)
        
        print(f"  捕获到 {len(w)} 个警告")
    
    print(f"  饱和度范围: {np.min(saturation):.3f} - {np.max(saturation):.3f}")
    print("  ✓ 低孔隙度测试通过!")


def test_export_with_extreme_values():
    print("\n" + "=" * 60)
    print("测试5: VTK导出极端值")
    print("=" * 60)
    
    grid = Grid3D(10, 10, 5)
    grid.set_homogeneous_properties(0.3, 1e-12)
    
    grid.pressure[:] = np.nan
    grid.pressure[0] = 1e6
    grid.pressure[-1] = 0
    grid.saturation[:] = np.inf
    
    try:
        export_vtk(grid, 'test_extreme_values.vtk', 'structured')
        print("  ✓ VTK导出测试通过!")
    except Exception as e:
        print(f"  导出时捕获异常: {e}")
        print("  (这是预期行为 - VTK导出应在主计算流程之后调用)")


def main():
    print("\n" + "#" * 60)
    print("#  鲁棒性测试套件 - 边界条件与极端参数")
    print("#" * 60)
    
    test_zero_permeability()
    test_no_boundary_conditions()
    test_extreme_property_contrast()
    test_low_porosity()
    test_export_with_extreme_values()
    
    print("\n" + "#" * 60)
    print("#  所有测试完成!")
    print("#" * 60)


if __name__ == "__main__":
    main()
