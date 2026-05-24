!------------------------------------------------------------------------------
! Density contour module for void analysis
! Computes mean density in spherical shells from void centers
! Uses OpenMP parallelization for multi-void processing
!
! Reference: void_stack.f90
!------------------------------------------------------------------------------
module density_contour
   use omp_lib
   use iso_fortran_env, only: output_unit
   implicit none

contains

   subroutine compute_vdp( &
      void_x, void_y, void_z, void_r, n_voids, &
      density_file, grid_size, box_size, &
      radius_multiples, n_bins, &
      mean_density, &
      n_threads, verbose &
      )
      implicit none

      integer, intent(in) :: n_voids
      real*8, intent(in) :: void_x(n_voids), void_y(n_voids), void_z(n_voids)
      real*8, intent(in) :: void_r(n_voids)

      character(*), intent(in) :: density_file
      integer, intent(in) :: grid_size
      real*8, intent(in) :: box_size

      integer, intent(in) :: n_bins
      real*8, intent(in) :: radius_multiples(n_bins + 1)

      real*8, intent(out) :: mean_density(n_voids, n_bins)

      integer, intent(in) :: n_threads
      integer, intent(in) :: verbose

      real*4, allocatable :: density_field(:, :, :)
      real*8 :: cell_size, progress
      integer :: i, j, k, ivoid, ibin, iostat
      integer :: idx, idy, idz, idx_s, idy_s, idz_s
      real*8 :: x, y, z, r, dis, dx, dy, dz, r2_max, r2
      integer :: n_search, progress_count, progress_step
      integer*8 :: shell_count(n_bins)
      real*8 :: shell_sum(n_bins), r2_bins(n_bins + 1)

      cell_size = box_size / dble(grid_size)
      mean_density = 0.0_8

      call omp_set_num_threads(n_threads)

      write(output_unit,*) 'ENTERING COMPUTE_VDP, output_unit=', output_unit
      flush(output_unit)

      allocate(density_field(grid_size, grid_size, grid_size))
      open(unit=10, file=density_file, form='unformatted', access='stream',status='old', iostat=iostat)
      if (iostat /= 0) then
         write (output_unit, *) 'Error: Cannot open density file: ', trim(density_file)
         flush(output_unit)
         stop 1
      end if
      read(10, iostat=iostat) density_field
      close(10)

      density_field = density_field + 1.0_4

      if (verbose > 0) then
         write (output_unit, '(A,I0)') '  Grid size: ', grid_size
         flush(output_unit)
         write (output_unit, '(A,F10.4)') '  Cell size: ', cell_size
         flush(output_unit)
         write (output_unit, '(A,I0)') '  Number of voids: ', n_voids
         flush(output_unit)
         write (output_unit, '(A,I0)') '  Number of bins: ', n_bins
         flush(output_unit)
         write (output_unit, '(A,I0)') '  Number of threads: ', n_threads
         flush(output_unit)
         write (output_unit, '(A,F10.4,A,F10.4)') '  Density range: ',minval(density_field), ' to ', maxval(density_field)
         flush(output_unit)
      end if
      ! return

      progress_step = max(1, n_voids / 20)
      progress_count = 0
      r2_bins = radius_multiples ** 2
      r2_max = r2_bins(n_bins + 1)

      !$OMP PARALLEL DO  default(shared)  schedule(dynamic) &
      !$OMP PRIVATE(ivoid, x, y, z, r, idx, idy, idz, dx, dy, dz, &
      !$OMP n_search, i, j, k, ibin, dis, shell_sum, shell_count, &
      !$OMP r2, idx_s, idy_s, idz_s)
      do ivoid = 1, n_voids
         x = void_x(ivoid) / cell_size
         y = void_y(ivoid) / cell_size
         z = void_z(ivoid) / cell_size
         r = void_r(ivoid) / cell_size
         r2 = 1.0_8 / (r ** 2)

         idx = floor(x)
         idy = floor(y)
         idz = floor(z)

         dx = x - dble(idx)
         dy = y - dble(idy)
         dz = z - dble(idz)

         n_search = ceiling(r * radius_multiples(n_bins+1))

         shell_sum = 0.0_8
         shell_count = 0_8

         do i = -n_search, n_search+1
            do j = -n_search, n_search+1
               do k = -n_search, n_search+1
                  dis = ((dble(i) - dx)**2 + (dble(j) - dy)**2 + (dble(k) - dz)**2) * r2
                  if (dis > r2_max) cycle

                  ibin = r_bin(dis, r2_bins, n_bins)
                  if (ibin < 1 .or. ibin > n_bins) cycle

                  idx_s = modulo(idx + i, grid_size) + 1
                  idy_s = modulo(idy + j, grid_size) + 1
                  idz_s = modulo(idz + k, grid_size) + 1

                  shell_sum(ibin) = shell_sum(ibin) + density_field(idx_s, idy_s, idz_s)
                  shell_count(ibin) = shell_count(ibin) + 1_8
               end do
            end do
         end do


         do ibin = 1, n_bins
            if (shell_count(ibin) > 0_8) then
               mean_density(ivoid, ibin) = shell_sum(ibin) / dble(shell_count(ibin))-1.0_8
            end if
         enddo

         if (verbose > 0) then
            if (mod(ivoid, progress_step) == 0) then
               progress = 100.0_8 * dble(ivoid) / dble(n_voids)
               write (output_unit, '(A,F6.1,A,I0,A,I0,A)') 'Progress: ', progress, '% (',ivoid, '/', n_voids, ')'
               flush(output_unit)
            end if
         end if
      end do
      !$OMP END PARALLEL DO

      deallocate(density_field)

      if (verbose > 0) then
         write (output_unit, '(A)') '  VDP computation complete.'
         flush(output_unit)
      end if

   end subroutine compute_vdp

   integer function r_bin(xx,r2_bins,n_bins)
      real(8), intent(in) :: xx
      integer, intent(in) :: n_bins
      real(8),intent(in) :: r2_bins(n_bins+1)
      integer :: il,ir

      il = 1; ir = n_bins+1
      do while (ir-il > 1)
         r_bin = (il+ir)/2
         if (xx < r2_bins(r_bin)) then
            ir = r_bin
         else
            il = r_bin
         end if
      enddo
      if (il > n_bins) il=n_bins
      r_bin=il
   end function

end module density_contour
