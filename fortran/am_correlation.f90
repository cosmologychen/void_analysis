!------------------------------------------------------------------------------
! Angular momentum correlation module
! Computes AM-AM correlations in distance bins with OpenMP parallelization
!------------------------------------------------------------------------------
module am_correlation
    implicit none

contains

    ! AM direction correlation: computes cos(theta_ij) in distance bins
    subroutine am_direction_correlation(pos, L_norm, n, r_edges, n_bins, box_size, &
                                       cos_sum, n_pairs)
        implicit none
        real*8, intent(in) :: pos(n, 3)
        real*8, intent(in) :: L_norm(n, 3)
        real*8, intent(in) :: r_edges(n_bins + 1)
        integer, intent(in) :: n, n_bins
        real*8, intent(in) :: box_size
        real*8, intent(out) :: cos_sum(n_bins)
        integer*8, intent(out) :: n_pairs(n_bins)

        integer :: i, j, bin_idx
        real*8 :: r_ij, dx, dy, dz, cos_ij
        real*8 :: L1x, L1y, L1z, L2x, L2y, L2z

        cos_sum = 0.0_8
        n_pairs = 0_8

        !$omp parallel do private(i, j, dx, dy, dz, r_ij, bin_idx, &
        !$omp L1x, L1y, L1z, L2x, L2y, L2z, cos_ij) &
        !$omp reduction(+:cos_sum, n_pairs)
        do i = 1, n
            do j = i + 1, n
                dx = pos(i, 1) - pos(j, 1)
                dy = pos(i, 2) - pos(j, 2)
                dz = pos(i, 3) - pos(j, 3)
                
                ! PBC Minimum Image Convention
                dx = mod(dx + box_size / 2.0_8, box_size) - box_size / 2.0_8
                dy = mod(dy + box_size / 2.0_8, box_size) - box_size / 2.0_8
                dz = mod(dz + box_size / 2.0_8, box_size) - box_size / 2.0_8
                
                r_ij = sqrt(dx*dx + dy*dy + dz*dz)

                bin_idx = 0
                do while (bin_idx < n_bins)
                    if (r_ij >= r_edges(bin_idx + 1)) then
                        bin_idx = bin_idx + 1
                    else
                        exit
                    end if
                end do

                if (bin_idx > 0 .and. bin_idx <= n_bins) then
                    L1x = L_norm(i, 1)
                    L1y = L_norm(i, 2)
                    L1z = L_norm(i, 3)
                    L2x = L_norm(j, 1)
                    L2y = L_norm(j, 2)
                    L2z = L_norm(j, 3)

                    cos_ij = L1x*L2x + L1y*L2y + L1z*L2z

                    cos_sum(bin_idx) = cos_sum(bin_idx) + cos_ij
                    n_pairs(bin_idx) = n_pairs(bin_idx) + 1
                end if
            end do
        end do
        !$omp end parallel do

    end subroutine am_direction_correlation

    ! AM magnitude correlation: computes L_i * L_j in distance bins
    subroutine am_magnitude_correlation(pos, L_mag, n, r_edges, n_bins, box_size, &
                                       L_prod_sum, n_pairs)
        implicit none
        real*8, intent(in) :: pos(n, 3)
        real*8, intent(in) :: L_mag(n)
        real*8, intent(in) :: r_edges(n_bins + 1)
        integer, intent(in) :: n, n_bins
        real*8, intent(in) :: box_size
        real*8, intent(out) :: L_prod_sum(n_bins)
        integer*8, intent(out) :: n_pairs(n_bins)

        integer :: i, j, bin_idx
        real*8 :: r_ij, dx, dy, dz, L_prod

        L_prod_sum = 0.0_8
        n_pairs = 0_8

        !$omp parallel do private(i, j, dx, dy, dz, r_ij, bin_idx, L_prod) &
        !$omp reduction(+:L_prod_sum, n_pairs)
        do i = 1, n
            do j = i + 1, n
                dx = pos(i, 1) - pos(j, 1)
                dy = pos(i, 2) - pos(j, 2)
                dz = pos(i, 3) - pos(j, 3)
                
                ! PBC Minimum Image Convention
                dx = dx - box_size * anint(dx / box_size)
                dy = dy - box_size * anint(dy / box_size)
                dz = dz - box_size * anint(dz / box_size)
                
                r_ij = sqrt(dx*dx + dy*dy + dz*dz)

                bin_idx = 0
                do while (bin_idx < n_bins)
                    if (r_ij >= r_edges(bin_idx + 1)) then
                        bin_idx = bin_idx + 1
                    else
                        exit
                    end if
                end do

                if (bin_idx > 0 .and. bin_idx <= n_bins) then
                    L_prod = L_mag(i) * L_mag(j)
                    L_prod_sum(bin_idx) = L_prod_sum(bin_idx) + L_prod
                    n_pairs(bin_idx) = n_pairs(bin_idx) + 1
                end if
            end do
        end do
        !$omp end parallel do

    end subroutine am_magnitude_correlation

    ! AM-distance correlation: computes L_dot, L_mag_product, cos_angle in bins
    subroutine am_distance_correlation(pos, Lx, Ly, Lz, L_mag, n, &
                                       r_edges, n_bins, box_size, &
                                       L_dot_sum, L_prod_sum, cos_sum, n_pairs)
        implicit none
        real*8, intent(in) :: pos(n, 3)
        real*8, intent(in) :: Lx(n), Ly(n), Lz(n), L_mag(n)
        real*8, intent(in) :: r_edges(n_bins + 1)
        integer, intent(in) :: n, n_bins
        real*8, intent(in) :: box_size
        real*8, intent(out) :: L_dot_sum(n_bins)
        real*8, intent(out) :: L_prod_sum(n_bins)
        real*8, intent(out) :: cos_sum(n_bins)
        integer*8, intent(out) :: n_pairs(n_bins)

        integer :: i, j, bin_idx
        real*8 :: r_ij, dx, dy, dz
        real*8 :: L_dot, L_prod, cos_ij
        real*8 :: Li_x, Li_y, Li_z, Lj_x, Lj_y, Lj_z

        L_dot_sum = 0.0_8
        L_prod_sum = 0.0_8
        cos_sum = 0.0_8
        n_pairs = 0_8

        !$omp parallel do private(i, j, dx, dy, dz, r_ij, bin_idx, &
        !$omp Li_x, Li_y, Li_z, Lj_x, Lj_y, Lj_z, &
        !$omp L_dot, L_prod, cos_ij) &
        !$omp reduction(+:L_dot_sum, L_prod_sum, cos_sum, n_pairs)
        do i = 1, n
            do j = i + 1, n
                dx = pos(i, 1) - pos(j, 1)
                dy = pos(i, 2) - pos(j, 2)
                dz = pos(i, 3) - pos(j, 3)
                
                ! PBC Minimum Image Convention
                dx = dx - box_size * anint(dx / box_size)
                dy = dy - box_size * anint(dy / box_size)
                dz = dz - box_size * anint(dz / box_size)
                
                r_ij = sqrt(dx*dx + dy*dy + dz*dz)

                bin_idx = 0
                do while (bin_idx < n_bins)
                    if (r_ij >= r_edges(bin_idx + 1)) then
                        bin_idx = bin_idx + 1
                    else
                        exit
                    end if
                end do

                if (bin_idx > 0 .and. bin_idx <= n_bins) then
                    Li_x = Lx(i)
                    Li_y = Ly(i)
                    Li_z = Lz(i)
                    Lj_x = Lx(j)
                    Lj_y = Ly(j)
                    Lj_z = Lz(j)

                    L_dot = Li_x*Lj_x + Li_y*Lj_y + Li_z*Lj_z
                    L_prod = L_mag(i) * L_mag(j)

                    if (L_prod > 0.0_8) then
                        cos_ij = L_dot / L_prod
                    else
                        cos_ij = 0.0_8
                    end if

                    L_dot_sum(bin_idx) = L_dot_sum(bin_idx) + L_dot
                    L_prod_sum(bin_idx) = L_prod_sum(bin_idx) + L_prod
                    cos_sum(bin_idx) = cos_sum(bin_idx) + cos_ij
                    n_pairs(bin_idx) = n_pairs(bin_idx) + 1
                end if
            end do
        end do
        !$omp end parallel do

    end subroutine am_distance_correlation

end module am_correlation
