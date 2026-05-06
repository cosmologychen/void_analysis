!------------------------------------------------------------------------------
! Density contour module for void analysis
! Computes mean density in spherical shells from void centers
! Uses OpenMP parallelization for multi-void processing
!
! Reference: void_stack.f90
!------------------------------------------------------------------------------
module density_contour
    use omp_lib
    implicit none

contains

    subroutine compute_vdp( &
        void_x, void_y, void_z, void_r, n_voids, &
        density_file, grid_size, box_size, &
        radius_multiples, n_bins, &
        mean_density, n_cells, &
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
        integer*8, intent(out) :: n_cells(n_voids, n_bins)
        
        integer, intent(in) :: n_threads
        integer, intent(in) :: verbose
        
        real*4, allocatable :: density_field(:, :, :)
        real*8 :: cell_size, progress
        integer :: i, j, k, ivoid, ibin, iostat
        integer :: idx, idy, idz
        real*8 :: x, y, z, r, dis
        real*8 :: r_low, r_up, r_max
        integer :: n_search, progress_count, progress_step
        integer*8 :: shell_count
        real*8 :: shell_sum
        
        cell_size = box_size / dble(grid_size)
        mean_density = 0.0_8
        n_cells = 0_8
        
        call omp_set_num_threads(n_threads)
        
        allocate(density_field(grid_size, grid_size, grid_size))
        open(unit=10, file=density_file, form='unformatted', access='stream',status='old', iostat=iostat)
        if (iostat /= 0) then
            write (*, *) 'Error: Cannot open density file: ', trim(density_file)
            stop 1
        end if
        read(10, iostat=iostat) density_field
        close(10)
        
        if (verbose > 0) then
            write (*, '(A,I0)') '  Grid size: ', grid_size
            write (*, '(A,F10.4)') '  Cell size: ', cell_size
            write (*, '(A,I0)') '  Number of voids: ', n_voids
            write (*, '(A,I0)') '  Number of bins: ', n_bins
            write (*, '(A,I0)') '  Number of threads: ', n_threads
            write (*, '(A,F10.4,A,F10.4)') '  Density range: ', &
                minval(density_field), ' to ', maxval(density_field)
        end if
        
        progress_step = max(1, n_voids / 20)
        progress_count = 0
        
        !$OMP PARALLEL DO PRIVATE(ivoid, x, y, z, r, r_max, n_search, &
        !$OMP ibin, r_low, r_up, i, j, k, idx, idy, idz, dis, shell_sum, shell_count) &
        !$OMP SHARED(void_x, void_y, void_z, void_r, n_voids, &
        !$OMP density_field, grid_size, cell_size, radius_multiples, n_bins, &
        !$OMP mean_density, n_cells, verbose, progress_count, progress_step) &
        !$OMP SCHEDULE(DYNAMIC)
        do ivoid = 1, n_voids
            x = void_x(ivoid) / cell_size
            y = void_y(ivoid) / cell_size
            z = void_z(ivoid) / cell_size
            r = void_r(ivoid) / cell_size
            
            r_max = r * radius_multiples(n_bins + 1)
            n_search = int(r_max) + 2
            
            do ibin = 1, n_bins
                r_low = (r * radius_multiples(ibin))**2
                r_up = (r * radius_multiples(ibin + 1))**2
                
                shell_sum = 0.0_8
                shell_count = 0_8
                
                do i = -n_search, n_search
                    do j = -n_search, n_search
                        do k = -n_search, n_search
                            dis = dble(i*i + j*j + k*k)
                            
                            if (dis >= r_low .and. dis < r_up) then
                                idx = mod(int(x) + i + grid_size, grid_size) + 1
                                idy = mod(int(y) + j + grid_size, grid_size) + 1
                                idz = mod(int(z) + k + grid_size, grid_size) + 1
                                
                                shell_sum = shell_sum + density_field(idx, idy, idz)
                                shell_count = shell_count + 1_8
                            end if
                        end do
                    end do
                end do
                
                if (shell_count > 0_8) then
                    mean_density(ivoid, ibin) = shell_sum / dble(shell_count)
                    n_cells(ivoid, ibin) = shell_count
                end if
            end do
            
            if (verbose > 0) then
                !$OMP ATOMIC
                progress_count = progress_count + 1
                
                if (mod(progress_count, progress_step) == 0) then
                    !$OMP CRITICAL
                    progress = 100.0_8 * dble(progress_count) / dble(n_voids)
                    write (*, '(A,F6.1,A,I0,A,I0,A)') 'Progress: ', progress, '% (', &
                        progress_count, '/', n_voids, ')'
                    !$OMP END CRITICAL
                end if
            end if
        end do
        !$OMP END PARALLEL DO
        
        deallocate(density_field)
        
        if (verbose > 0) then
            write (*, '(A)') '  VDP computation complete.'
        end if
        
    end subroutine compute_vdp

end module density_contour
