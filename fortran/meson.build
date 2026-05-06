project('density_contour', 'c', 'fortran')
py = import('python').find_installation(pure: false)
py_dep = py.dependency()

incdir_numpy = run_command(py,
  ['-c', 'import numpy; print(numpy.get_include())'],
  check: true
).stdout().strip()
incdir_f2py = run_command(py,
  ['-c', 'import numpy.f2py; print(numpy.f2py.get_include())'],
  check: true
).stdout().strip()

inc_np = include_directories(incdir_numpy, incdir_f2py)

omp = dependency('openmp')

py.extension_module(
  'density_contour',
  ['density_contour.f90', 'density_contourmodule.c', 'fortranobject.c'],
  include_directories: inc_np,
  dependencies: [py_dep, omp],
  install: true,
  subdir: 'void_analysis/fortran'
)
