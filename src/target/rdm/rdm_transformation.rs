//! Implementation of symmetry transformations for RDMs.

use std::fmt;
use std::ops::Mul;

use approx;
use itertools::Itertools;
use nalgebra::Vector3;
use ndarray::linalg::kron;
use ndarray::{Array2, Dimension, LinalgScalar, ScalarOperand, array, s};
use ndarray_linalg::types::Lapack;
use num_complex::{Complex, ComplexFloat};

use crate::angmom::spinor_rotation_3d::{SpinConstraint, SpinOrbitCoupled, StructureConstraint};
use crate::permutation::{IntoPermutation, Permutation};
use crate::symmetry::symmetry_element::symmetry_operation::SpecialSymmetryTransformation;
use crate::symmetry::symmetry_element::{RotationGroup, SymmetryElement, SymmetryOperation, TRROT};
use crate::symmetry::symmetry_element_order::ElementOrder;
use crate::symmetry::symmetry_transformation::{
    ComplexConjugationTransformable, DefaultTimeReversalTransformable, SpatialUnitaryTransformable,
    SpinUnitaryTransformable, SymmetryTransformable, TimeReversalTransformable,
    TransformationError, assemble_sh_rotation_3d_matrices, assemble_spinor_rotation_matrices,
    generate_permutation_matrix_by_atoms,
};
use crate::target::rdm::RDM;

// ======================================
// Uncoupled spin and spatial coordinates
// ======================================

// ---------------------------
// SpatialUnitaryTransformable
// ---------------------------
impl<'a, T, D> SpatialUnitaryTransformable for RDM<'a, T, SpinConstraint, D>
where
    T: ComplexFloat + LinalgScalar + ScalarOperand + Copy + Lapack,
    f64: Into<T>,
    D: Dimension,
{
    fn transform_spatial_mut(
        &mut self,
        rmat: &Array2<f64>,
        perm: Option<&Permutation<usize>>,
    ) -> Result<&mut Self, TransformationError> {
        let tmatss: Vec<Vec<Array2<T>>> = assemble_sh_rotation_3d_matrices(&self.baos, rmat, None)
            .map_err(|err| TransformationError(err.to_string()))?
            .iter()
            .map(|tmats| {
                tmats
                    .iter()
                    .map(|tmat| tmat.mapv(|x| x.into()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let component_boundary_indices = self
            .baos
            .iter()
            .scan(0, |acc, bao| {
                let start_index = *acc;
                *acc += bao.n_funcs();
                Some((start_index, *acc))
            })
            .collect::<Vec<_>>();
        assert_eq!(tmatss.len(), component_boundary_indices.len());
        assert_eq!(
            tmatss.len(),
            self.structure_constraint
                .n_explicit_comps_per_coefficient_matrix()
        );

        let dim = self.baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
        let mut tmat_full = Array2::<T>::zeros((dim, dim));
        self.baos
            .iter()
            .zip(component_boundary_indices.iter())
            .zip(tmatss)
            .for_each(|((bao, (comp_start, _)), tmats)| {
                bao.shell_boundary_indices()
                    .into_iter()
                    .zip(tmats)
                    .for_each(|((shell_start_0, shell_end_0), tmat_shell)| {
                        let shell_start = shell_start_0 + comp_start;
                        let shell_end = shell_end_0 + comp_start;
                        tmat_full
                            .slice_mut(s![shell_start..shell_end, shell_start..shell_end])
                            .assign(&tmat_shell);
                    });
            });

        let permutation_matrices = if let Some(perm) = perm {
            self.baos
                .iter()
                .map(|bao| {
                    generate_permutation_matrix_by_atoms(perm, bao)
                        .map(|pmat| pmat.mapv(|v| if v { T::one() } else { T::zero() }))
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| TransformationError(err.to_string()))?
        } else {
            self.baos
                .iter()
                .map(|bao| {
                    let mut pmat = Array2::from_elem((bao.n_funcs(), bao.n_funcs()), false);
                    pmat.diag_mut().fill(true);
                    pmat.mapv(|v| if v { T::one() } else { T::zero() })
                })
                .collect_vec()
        };
        let mut pmat_full = Array2::<T>::zeros((dim, dim));
        component_boundary_indices
            .iter()
            .zip(permutation_matrices)
            .for_each(|((comp_start, comp_end), pmat)| {
                pmat_full
                    .slice_mut(s![*comp_start..*comp_end, *comp_start..*comp_end])
                    .assign(&pmat);
            });

        // tmat = P·T(original basis), which is identical to T(permuted basis)·P.
        // We use T(original basis) since we have passed `perm=None` to
        // `assemble_sh_rotation_3d_matrices`.
        let tmat = pmat_full.dot(&tmat_full);
        let tmat_t = tmat.t().as_standard_layout().into_owned();

        let rdms = self
            .rdms
            .iter()
            .map(|rdm| {
                let n_rest = rdm.len() / dim;
                let mut rdm_2d = rdm
                    .to_shape((dim, n_rest))
                    .map_err(|err| TransformationError(err.to_string()))?
                    .into_owned(); // rdm_2d is now a n × nʳ⁻¹ matrix.

                for _ in 0..rdm.ndim() {
                    rdm_2d = rdm_2d
                        .t()
                        .dot(&tmat_t)
                        .into_shape_with_order((dim, n_rest))
                        .map_err(|err| TransformationError(err.to_string()))?;
                }
                rdm_2d
                    .into_shape_with_order(rdm.raw_dim())
                    .map_err(|err| TransformationError(err.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.rdms = rdms;
        Ok(self)
    }
}

// ------------------------
// SpinUnitaryTransformable
// ------------------------

// ~~~~~~~~~~~~~
// For real RDMs
// ~~~~~~~~~~~~~

impl<'a, D> SpinUnitaryTransformable for RDM<'a, f64, SpinConstraint, D>
where
    D: Dimension,
{
    /// Performs a spin transformation in-place.
    ///
    /// # Arguments
    ///
    /// * `dmat` - The two-dimensional representation matrix of the transformation in the basis of
    ///   the $`\{ \alpha, \beta \}`$ spinors (*i.e.* decreasing $`m`$ order).
    fn transform_spin_mut(
        &mut self,
        dmat: &Array2<Complex<f64>>,
    ) -> Result<&mut Self, TransformationError> {
        let cdmat = dmat.view().split_complex();
        if approx::relative_ne!(
            cdmat.im.map(|x| x.powi(2)).sum().sqrt(),
            0.0,
            epsilon = 1e-14,
            max_relative = 1e-14,
        ) {
            log::error!("Spin transformation matrix is complex-valued:\n{dmat}");
            Err(TransformationError(
                "Complex spin transformations cannot be performed with real coefficients."
                    .to_string(),
            ))
        } else {
            let rdmat = cdmat.re.to_owned();
            match self.structure_constraint {
                SpinConstraint::Restricted(_) => {
                    if approx::relative_eq!(
                        (&rdmat - Array2::<f64>::eye(2))
                            .map(|x| x.abs().powi(2))
                            .sum()
                            .sqrt(),
                        0.0,
                        epsilon = 1e-14,
                        max_relative = 1e-14,
                    ) || approx::relative_eq!(
                        (&rdmat + Array2::<f64>::eye(2))
                            .map(|x| x.abs().powi(2))
                            .sum()
                            .sqrt(),
                        0.0,
                        epsilon = 1e-14,
                        max_relative = 1e-14,
                    ) {
                        // Identity or negative-identity spin rotation
                        // RDMs always have even ranks.
                        Ok(self)
                    } else {
                        log::error!("Unsupported spin transformation matrix:\n{}", rdmat);
                        Err(TransformationError(
                            "Only the identity or negative identity spin transformations are possible with restricted spin constraint."
                                .to_string(),
                        ))
                    }
                }
                SpinConstraint::Unrestricted(nspins, _increasingm) => {
                    // Only spin flip possible, so the order of the basis in which `dmat` is
                    // expressed and the order of the spin blocks do not need to match.
                    if nspins != 2 {
                        return Err(TransformationError(
                            "Only two-component spinor transformations are supported for now."
                                .to_string(),
                        ));
                    }
                    let dmat_y = array![[0.0, -1.0], [1.0, 0.0]];
                    if approx::relative_eq!(
                        (&rdmat - Array2::<f64>::eye(2))
                            .map(|x| x.abs().powi(2))
                            .sum()
                            .sqrt(),
                        0.0,
                        epsilon = 1e-14,
                        max_relative = 1e-14,
                    ) || approx::relative_eq!(
                        (&rdmat + Array2::<f64>::eye(2))
                            .map(|x| x.abs().powi(2))
                            .sum()
                            .sqrt(),
                        0.0,
                        epsilon = 1e-14,
                        max_relative = 1e-14,
                    ) {
                        // Identity or negative-identity spin rotation
                        // RDMs always have even ranks.
                        Ok(self)
                    } else if approx::relative_eq!(
                        (&rdmat - &dmat_y).map(|x| x.abs().powi(2)).sum().sqrt(),
                        0.0,
                        epsilon = 1e-14,
                        max_relative = 1e-14,
                    ) {
                        // π-rotation about y-axis, effectively spin-flip
                        let spinss = self.unrestricted_spin_patterns.as_ref().ok_or_else(|| {
                            TransformationError("No unrestricted spin patterns found.".to_string())
                        })?;
                        if !spinss.iter().all(|spins| {
                            spins
                                .iter()
                                .all(|&(twoj, twomj)| twoj == 1 && (twomj == 1 || twomj == -1))
                        }) {
                            return Err(TransformationError("Unexpected `twoj` and/or `twomj` values for unrestricted spin constraint with two spin spaces.".to_string()));
                        }

                        let signs = spinss
                            .iter()
                            .map(|spins| {
                                spins
                                    .iter()
                                    .map(|(twoj, twomj)| {
                                        // (-1)^{j-m}
                                        let twoj_i16 = i16::try_from(*twoj).expect(
                                            "Unable to convert `twoj` from `u16` to `i16`.",
                                        );
                                        if ((twoj_i16 - twomj) / 2) % 2 == 0 {
                                            1i8
                                        } else {
                                            -1i8
                                        }
                                    })
                                    .product::<i8>()
                            })
                            .collect_vec();
                        self.rdms.iter_mut().zip(signs).for_each(|(rdm, sign)| {
                            if sign == -1 {
                                *rdm = -rdm.clone();
                            }
                        });
                        self.unrestricted_spin_patterns
                            .as_mut()
                            .map(|spinss| {
                                spinss.iter_mut().for_each(|spins| {
                                    spins.iter_mut().for_each(|(_twoj, twomj)| *twomj = -*twomj)
                                })
                            })
                            .ok_or_else(|| {
                                TransformationError(
                                    "No unrestricted spin patterns found.".to_string(),
                                )
                            })?;
                        self.reorder_rdms_by_unrestricted_spin_patterns()
                            .map_err(|err| TransformationError(err.to_string()))?;
                        Ok(self)
                    } else if approx::relative_eq!(
                        (&rdmat + &dmat_y).map(|x| x.abs().powi(2)).sum().sqrt(),
                        0.0,
                        epsilon = 1e-14,
                        max_relative = 1e-14,
                    ) {
                        // 3π-rotation about y-axis, effectively negative spin-flip
                        let spinss = self.unrestricted_spin_patterns.as_ref().ok_or_else(|| {
                            TransformationError("No unrestricted spin patterns found.".to_string())
                        })?;
                        if !spinss.iter().all(|spins| {
                            spins
                                .iter()
                                .all(|&(twoj, twomj)| twoj == 1 && (twomj == 1 || twomj == -1))
                        }) {
                            return Err(TransformationError("Unexpected `twoj` and/or `twomj` values for unrestricted spin constraint with two spin spaces.".to_string()));
                        }

                        let signs = spinss
                            .iter()
                            .map(|spins| {
                                spins
                                    .iter()
                                    .map(|(twoj, twomj)| {
                                        // (-1)^{2j} * (-1)^{j-m}
                                        let twoj_i16 = i16::try_from(*twoj).expect(
                                            "Unable to convert `twoj` from `u16` to `i16`.",
                                        );
                                        if (twoj_i16 + (twoj_i16 - twomj) / 2) % 2 == 0 {
                                            1i8
                                        } else {
                                            -1i8
                                        }
                                    })
                                    .product::<i8>()
                            })
                            .collect_vec();
                        self.rdms.iter_mut().zip(signs).for_each(|(rdm, sign)| {
                            if sign == -1 {
                                *rdm = -rdm.clone();
                            }
                        });
                        self.unrestricted_spin_patterns
                            .as_mut()
                            .map(|spinss| {
                                spinss.iter_mut().for_each(|spins| {
                                    spins.iter_mut().for_each(|(_twoj, twomj)| *twomj = -*twomj)
                                })
                            })
                            .ok_or_else(|| {
                                TransformationError(
                                    "No unrestricted spin patterns found.".to_string(),
                                )
                            })?;
                        self.reorder_rdms_by_unrestricted_spin_patterns()
                            .map_err(|err| TransformationError(err.to_string()))?;
                        Ok(self)
                    } else {
                        log::error!("Unsupported spin transformation matrix:\n{rdmat}");
                        Err(TransformationError(
                            "Only the identity or πy spin transformations are possible with unrestricted spin constraint."
                                .to_string(),
                        ))
                    }
                }
                SpinConstraint::Generalised(nspins, increasingm) => {
                    if nspins != 2 {
                        return Err(TransformationError(
                            "Only two-component spinor transformations are supported for now."
                                .to_string(),
                        ));
                    }

                    if !self.baos.iter().all_equal() {
                        return Err(TransformationError(
                            "Spin transformations with generalised spin constraint require identical `BasisAngularOrder`s for all explicit components.".to_string(),
                        ));
                    }
                    let nspatial = self.baos[0].n_funcs();
                    let tmat = if !increasingm {
                        kron(&rdmat, &Array2::eye(nspatial))
                    } else {
                        let rdmat_increasingm = array![
                            [rdmat[[1, 1]], rdmat[[1, 0]]],
                            [rdmat[[0, 1]], rdmat[[0, 0]]],
                        ];
                        kron(&rdmat_increasingm, &Array2::eye(nspatial))
                    };
                    let tmat_t = tmat.t().as_standard_layout().into_owned();

                    let dim = self.baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
                    let rdms = self
                        .rdms
                        .iter()
                        .map(|rdm| {
                            let n_rest = rdm.len() / dim;
                            let mut rdm_2d = rdm
                                .to_shape((dim, n_rest))
                                .map_err(|err| TransformationError(err.to_string()))?
                                .into_owned(); // rdm_2d is now a n × nʳ⁻¹ matrix.

                            for _ in 0..rdm.ndim() {
                                rdm_2d = rdm_2d
                                    .t()
                                    .dot(&tmat_t)
                                    .into_shape_with_order((dim, n_rest))
                                    .map_err(|err| TransformationError(err.to_string()))?;
                            }
                            rdm_2d
                                .into_shape_with_order(rdm.raw_dim())
                                .map_err(|err| TransformationError(err.to_string()))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    self.rdms = rdms;
                    Ok(self)
                }
            }
        }
    }
}

// ~~~~~~~~~~~~~~~~
// For complex RDMs
// ~~~~~~~~~~~~~~~~

impl<'a, D, T> SpinUnitaryTransformable for RDM<'a, Complex<T>, SpinConstraint, D>
where
    D: Dimension,
    T: Clone + From<f64>,
    Complex<T>: ComplexFloat<Real = T>
        + LinalgScalar
        + ScalarOperand
        + Lapack
        + Mul<Complex<T>, Output = Complex<T>>,
{
    /// Performs a spin transformation in-place.
    ///
    /// # Arguments
    ///
    /// * `dmat` - The two-dimensional representation matrix of the transformation in the basis of
    ///   the $`\{ \alpha, \beta \}`$ spinors (*i.e.* decreasing $`m`$ order).
    fn transform_spin_mut(
        &mut self,
        dmat: &Array2<Complex<f64>>,
    ) -> Result<&mut Self, TransformationError> {
        match self.structure_constraint {
            SpinConstraint::Restricted(_) => {
                if approx::relative_eq!(
                    (dmat - Array2::<Complex<f64>>::eye(2))
                        .map(|x| x.abs().powi(2))
                        .sum()
                        .sqrt(),
                    0.0,
                    epsilon = 1e-14,
                    max_relative = 1e-14,
                ) || approx::relative_eq!(
                    (dmat + Array2::<Complex<f64>>::eye(2))
                        .map(|x| x.abs().powi(2))
                        .sum()
                        .sqrt(),
                    0.0,
                    epsilon = 1e-14,
                    max_relative = 1e-14,
                ) {
                    // Identity or negative-identity spin rotation
                    // RDMs always have even ranks.
                    Ok(self)
                } else {
                    log::error!("Unsupported spin transformation matrix:\n{}", dmat);
                    Err(TransformationError(
                        "Only the identity or negative identity spin transformations are possible with restricted spin constraint."
                            .to_string(),
                    ))
                }
            }
            SpinConstraint::Unrestricted(nspins, _increasingm) => {
                // Only spin flip possible, so the order of the basis in which `dmat` is
                // expressed and the order of the spin blocks do not need to match.
                if nspins != 2 {
                    return Err(TransformationError(
                        "Only two-component spinor transformations are supported for now."
                            .to_string(),
                    ));
                }
                let dmat_y = array![
                    [Complex::from(0.0), Complex::from(-1.0)],
                    [Complex::from(1.0), Complex::from(0.0)],
                ];
                if approx::relative_eq!(
                    (dmat - Array2::<Complex<f64>>::eye(2))
                        .map(|x| x.abs().powi(2))
                        .sum()
                        .sqrt(),
                    0.0,
                    epsilon = 1e-14,
                    max_relative = 1e-14,
                ) || approx::relative_eq!(
                    (dmat + Array2::<Complex<f64>>::eye(2))
                        .map(|x| x.abs().powi(2))
                        .sum()
                        .sqrt(),
                    0.0,
                    epsilon = 1e-14,
                    max_relative = 1e-14,
                ) {
                    // Identity or negative spin rotation
                    // RDMs always have even ranks.
                    Ok(self)
                } else if approx::relative_eq!(
                    (dmat - &dmat_y).map(|x| x.abs().powi(2)).sum().sqrt(),
                    0.0,
                    epsilon = 1e-14,
                    max_relative = 1e-14,
                ) {
                    // π-rotation about y-axis, effectively spin-flip
                    let spinss = self.unrestricted_spin_patterns.as_ref().ok_or_else(|| {
                        TransformationError("No unrestricted spin patterns found.".to_string())
                    })?;
                    if !spinss.iter().all(|spins| {
                        spins
                            .iter()
                            .all(|&(twoj, twomj)| twoj == 1 && (twomj == 1 || twomj == -1))
                    }) {
                        return Err(TransformationError("Unexpected `twoj` and/or `twomj` values for unrestricted spin constraint with two spin spaces.".to_string()));
                    }

                    let signs = spinss
                        .iter()
                        .map(|spins| {
                            spins
                                .iter()
                                .map(|(twoj, twomj)| {
                                    // (-1)^{j-m}
                                    let twoj_i16 = i16::try_from(*twoj)
                                        .expect("Unable to convert `twoj` from `u16` to `i16`.");
                                    if ((twoj_i16 - twomj) / 2) % 2 == 0 {
                                        1i8
                                    } else {
                                        -1i8
                                    }
                                })
                                .product::<i8>()
                        })
                        .collect_vec();
                    self.rdms.iter_mut().zip(signs).for_each(|(rdm, sign)| {
                        if sign == -1 {
                            *rdm = -rdm.clone();
                        }
                    });
                    self.unrestricted_spin_patterns
                        .as_mut()
                        .map(|spinss| {
                            spinss.iter_mut().for_each(|spins| {
                                spins.iter_mut().for_each(|(_twoj, twomj)| *twomj = -*twomj)
                            })
                        })
                        .ok_or_else(|| {
                            TransformationError("No unrestricted spin patterns found.".to_string())
                        })?;
                    self.reorder_rdms_by_unrestricted_spin_patterns()
                        .map_err(|err| TransformationError(err.to_string()))?;
                    Ok(self)
                } else if approx::relative_eq!(
                    (dmat + &dmat_y).map(|x| x.abs().powi(2)).sum().sqrt(),
                    0.0,
                    epsilon = 1e-14,
                    max_relative = 1e-14,
                ) {
                    // 3π-rotation about y-axis, effectively negative spin-flip
                    let spinss = self.unrestricted_spin_patterns.as_ref().ok_or_else(|| {
                        TransformationError("No unrestricted spin patterns found.".to_string())
                    })?;
                    if !spinss.iter().all(|spins| {
                        spins
                            .iter()
                            .all(|&(twoj, twomj)| twoj == 1 && (twomj == 1 || twomj == -1))
                    }) {
                        return Err(TransformationError("Unexpected `twoj` and/or `twomj` values for unrestricted spin constraint with two spin spaces.".to_string()));
                    }

                    let signs = spinss
                        .iter()
                        .map(|spins| {
                            spins
                                .iter()
                                .map(|(twoj, twomj)| {
                                    // (-1)^{2j} * (-1)^{j-m}
                                    let twoj_i16 = i16::try_from(*twoj)
                                        .expect("Unable to convert `twoj` from `u16` to `i16`.");
                                    if (twoj_i16 + (twoj_i16 - twomj) / 2) % 2 == 0 {
                                        1i8
                                    } else {
                                        -1i8
                                    }
                                })
                                .product::<i8>()
                        })
                        .collect_vec();
                    self.rdms.iter_mut().zip(signs).for_each(|(rdm, sign)| {
                        if sign == -1 {
                            *rdm = -rdm.clone();
                        }
                    });
                    self.unrestricted_spin_patterns
                        .as_mut()
                        .map(|spinss| {
                            spinss.iter_mut().for_each(|spins| {
                                spins.iter_mut().for_each(|(_twoj, twomj)| *twomj = -*twomj)
                            })
                        })
                        .ok_or_else(|| {
                            TransformationError("No unrestricted spin patterns found.".to_string())
                        })?;
                    self.reorder_rdms_by_unrestricted_spin_patterns()
                        .map_err(|err| TransformationError(err.to_string()))?;
                    Ok(self)
                } else {
                    log::error!("Unsupported spin transformation matrix:\n{dmat}");
                    Err(TransformationError(
                        "Only the identity or πy spin transformations are possible with unrestricted spin constraint."
                            .to_string(),
                    ))
                }
            }
            SpinConstraint::Generalised(nspins, increasingm) => {
                if nspins != 2 {
                    return Err(TransformationError(
                        "Only two-component spinor transformations are supported for now."
                            .to_string(),
                    ));
                }

                if !self.baos.iter().all_equal() {
                    return Err(TransformationError(
                        "Spin transformations with generalised spin constraint require identical `BasisAngularOrder`s for all explicit components.".to_string(),
                    ));
                }
                let nspatial = self.baos[0].n_funcs();
                let tmat = {
                    if !increasingm {
                        kron(&dmat, &Array2::eye(nspatial))
                    } else {
                        let dmat_increasingm =
                            array![[dmat[[1, 1]], dmat[[1, 0]]], [dmat[[0, 1]], dmat[[0, 0]]],];
                        kron(&dmat_increasingm, &Array2::eye(nspatial))
                    }
                }
                .map(|v| Complex::<T>::new(v.re().into(), v.im().into()));
                let tmat_t = tmat.t().as_standard_layout().into_owned();
                let tmat_h = if self.complex_symmetric {
                    tmat_t.clone()
                } else {
                    tmat_t.map(|v| v.conj()).as_standard_layout().into_owned()
                };

                let dim = self.baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
                let rdms = self
                    .rdms
                    .iter()
                    .map(|rdm| {
                        let n_rest = rdm.len() / dim;
                        let mut rdm_2d = rdm
                            .to_shape((dim, n_rest))
                            .map_err(|err| TransformationError(err.to_string()))?
                            .into_owned(); // rdm_2d is now a n × nʳ⁻¹ matrix.

                        for _ in 0..(rdm.ndim() / 2) {
                            rdm_2d = rdm_2d
                                .t()
                                .dot(&tmat_t)
                                .into_shape_with_order((dim, n_rest))
                                .map_err(|err| TransformationError(err.to_string()))?;
                        }
                        for _ in (rdm.ndim() / 2)..rdm.ndim() {
                            rdm_2d = rdm_2d
                                .t()
                                .dot(&tmat_h)
                                .into_shape_with_order((dim, n_rest))
                                .map_err(|err| TransformationError(err.to_string()))?;
                        }
                        rdm_2d
                            .into_shape_with_order(rdm.raw_dim())
                            .map_err(|err| TransformationError(err.to_string()))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.rdms = rdms;

                Ok(self)
            }
        }
    }
}

// --------------------------------
// DefaultTimeReversalTransformable
// --------------------------------
impl<'a, T, D> DefaultTimeReversalTransformable for RDM<'a, T, SpinConstraint, D>
where
    D: Dimension,
    T: ComplexFloat + Lapack,
{
}

// ---------------------
// SymmetryTransformable
// ---------------------
impl<'a, T, D> SymmetryTransformable for RDM<'a, T, SpinConstraint, D>
where
    D: Dimension,
    T: ComplexFloat + Lapack,
    RDM<'a, T, SpinConstraint, D>:
        SpatialUnitaryTransformable + SpinUnitaryTransformable + TimeReversalTransformable,
{
    fn sym_permute_sites_spatial(
        &self,
        symop: &SymmetryOperation,
    ) -> Result<Permutation<usize>, TransformationError> {
        if (symop.generating_element.threshold().log10() - self.mol.threshold.log10()).abs() >= 3.0
        {
            log::warn!(
                "Symmetry operation threshold ({:.3e}) and molecule threshold ({:.3e}) \
                differ by more than three orders of magnitudes.",
                symop.generating_element.threshold(),
                self.mol.threshold
            )
        }
        symop
            .act_permute(&self.mol.molecule_ordinary_atoms())
            .ok_or(TransformationError(format!(
            "Unable to determine the atom permutation corresponding to the operation `{symop}`.",
        )))
    }
}

// ====================================
// Coupled spin and spatial coordinates
// ====================================

// ---------------------------
// SpatialUnitaryTransformable
// ---------------------------
impl<'a, T, D> SpatialUnitaryTransformable for RDM<'a, T, SpinOrbitCoupled, D>
where
    D: Dimension,
    T: ComplexFloat + Lapack,
{
    fn transform_spatial_mut(
        &mut self,
        _rmat: &Array2<f64>,
        _perm: Option<&Permutation<usize>>,
    ) -> Result<&mut Self, TransformationError> {
        Err(TransformationError(
            "Unable to apply only spatial transformations to a spin--orbit-coupled RDM."
                .to_string(),
        ))
    }
}

// ------------------------
// SpinUnitaryTransformable
// ------------------------
impl<'a, T, D> SpinUnitaryTransformable for RDM<'a, T, SpinOrbitCoupled, D>
where
    D: Dimension,
    T: ComplexFloat + Lapack,
{
    fn transform_spin_mut(
        &mut self,
        _dmat: &Array2<Complex<f64>>,
    ) -> Result<&mut Self, TransformationError> {
        Err(TransformationError(
            "Unable to apply only spin transformations to a spin--orbit-coupled RDM.".to_string(),
        ))
    }
}

// ---------------------------------------
// TimeReversalTransformable (non-default)
// ---------------------------------------
impl<'a, D> TimeReversalTransformable for RDM<'a, Complex<f64>, SpinOrbitCoupled, D>
where
    D: Dimension,
{
    fn transform_timerev_mut(&mut self) -> Result<&mut Self, TransformationError> {
        let t_element = SymmetryElement::builder()
            .threshold(1e-12)
            .proper_order(ElementOrder::Int(1))
            .proper_power(1)
            .raw_axis(Vector3::new(0.0, 0.0, 1.0))
            .kind(TRROT)
            .rotation_group(RotationGroup::SU2(true))
            .build()
            .unwrap();
        let t = SymmetryOperation::builder()
            .generating_element(t_element)
            .power(1)
            .build()
            .unwrap();
        let tmatss: Vec<Vec<Array2<Complex<f64>>>> =
            assemble_spinor_rotation_matrices(&self.baos, &t, None)
                .map_err(|err| TransformationError(err.to_string()))?;

        let component_boundary_indices = self
            .baos
            .iter()
            .scan(0, |acc, bao| {
                let start_index = *acc;
                *acc += bao.n_funcs();
                Some((start_index, *acc))
            })
            .collect::<Vec<_>>();
        assert_eq!(tmatss.len(), component_boundary_indices.len());
        assert_eq!(
            tmatss.len(),
            self.structure_constraint
                .n_explicit_comps_per_coefficient_matrix()
        );

        let dim = self.baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
        let mut tmat = Array2::<Complex<f64>>::zeros((dim, dim));
        self.baos
            .iter()
            .zip(component_boundary_indices.iter())
            .zip(tmatss)
            .for_each(|((bao, (comp_start, _)), tmats)| {
                bao.shell_boundary_indices()
                    .into_iter()
                    .zip(tmats)
                    .for_each(|((shell_start_0, shell_end_0), tmat_shell)| {
                        let shell_start = shell_start_0 + comp_start;
                        let shell_end = shell_end_0 + comp_start;
                        tmat.slice_mut(s![shell_start..shell_end, shell_start..shell_end])
                            .assign(&tmat_shell);
                    });
            });
        let tmat_t = tmat.t().as_standard_layout().into_owned();
        let tmat_h = if self.complex_symmetric {
            tmat_t.clone()
        } else {
            tmat_t.map(|v| v.conj()).as_standard_layout().into_owned()
        };

        self.transform_cc_mut()?;
        let rdms = self
            .rdms
            .iter()
            .map(|rdm| {
                let n_rest = rdm.len() / dim;
                let mut rdm_2d = rdm
                    .to_shape((dim, n_rest))
                    .map_err(|err| TransformationError(err.to_string()))?
                    .into_owned(); // rdm_2d is now a n × nʳ⁻¹ matrix.

                for _ in 0..(rdm.ndim() / 2) {
                    rdm_2d = rdm_2d
                        .t()
                        .dot(&tmat_t)
                        .into_shape_with_order((dim, n_rest))
                        .map_err(|err| TransformationError(err.to_string()))?;
                }
                for _ in (rdm.ndim() / 2)..rdm.ndim() {
                    rdm_2d = rdm_2d
                        .t()
                        .dot(&tmat_h)
                        .into_shape_with_order((dim, n_rest))
                        .map_err(|err| TransformationError(err.to_string()))?;
                }
                rdm_2d
                    .into_shape_with_order(rdm.raw_dim())
                    .map_err(|err| TransformationError(err.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.rdms = rdms;

        Ok(self)
    }
}

// ---------------------
// SymmetryTransformable
// ---------------------
impl<'a, D> SymmetryTransformable for RDM<'a, Complex<f64>, SpinOrbitCoupled, D>
where
    D: Dimension,
{
    // ----------------
    // Required methods
    // ----------------
    fn sym_permute_sites_spatial(
        &self,
        symop: &SymmetryOperation,
    ) -> Result<Permutation<usize>, TransformationError> {
        if (symop.generating_element.threshold().log10() - self.mol.threshold.log10()).abs() >= 3.0
        {
            log::warn!(
                "Symmetry operation threshold ({:.3e}) and molecule threshold ({:.3e}) \
                differ by more than three orders of magnitudes.",
                symop.generating_element.threshold(),
                self.mol.threshold
            )
        }
        symop
            .act_permute(&self.mol.molecule_ordinary_atoms())
            .ok_or(TransformationError(format!(
            "Unable to determine the atom permutation corresponding to the operation `{symop}`.",
        )))
    }

    // ----------------------------
    // Overwritten provided methods
    // ----------------------------
    fn sym_transform_spin_spatial_mut(
        &mut self,
        symop: &SymmetryOperation,
    ) -> Result<&mut Self, TransformationError> {
        let perm = self.sym_permute_sites_spatial(symop)?;
        let tmatss: Vec<Vec<Array2<Complex<f64>>>> =
            assemble_spinor_rotation_matrices(&self.baos, symop, None)
                .map_err(|err| TransformationError(err.to_string()))?;
        let component_boundary_indices = self
            .baos
            .iter()
            .scan(0, |acc, bao| {
                let start_index = *acc;
                *acc += bao.n_funcs();
                Some((start_index, *acc))
            })
            .collect::<Vec<_>>();
        assert_eq!(tmatss.len(), component_boundary_indices.len());
        assert_eq!(
            tmatss.len(),
            self.structure_constraint
                .n_explicit_comps_per_coefficient_matrix()
        );

        // Time reversal, if any.
        if symop.contains_time_reversal() {
            // The unitary part of time reversal has already been included in the `tmatss` generated
            // by `assemble_spinor_rotation_matrices`. We therefore only need to take care of the
            // complex conjugation of the coefficients. This must be done before the transformation
            // matrices are applied.
            self.transform_cc_mut()?;
        }

        let dim = self.baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
        let mut tmat_full = Array2::<Complex<f64>>::zeros((dim, dim));
        self.baos
            .iter()
            .zip(component_boundary_indices.iter())
            .zip(tmatss)
            .for_each(|((bao, (comp_start, _)), tmats)| {
                bao.shell_boundary_indices()
                    .into_iter()
                    .zip(tmats)
                    .for_each(|((shell_start_0, shell_end_0), tmat_shell)| {
                        let shell_start = shell_start_0 + comp_start;
                        let shell_end = shell_end_0 + comp_start;
                        tmat_full
                            .slice_mut(s![shell_start..shell_end, shell_start..shell_end])
                            .assign(&tmat_shell);
                    });
            });

        let permutation_matrices = self
            .baos
            .iter()
            .map(|bao| {
                generate_permutation_matrix_by_atoms(&perm, bao).map(|pmat| {
                    pmat.mapv(|v| {
                        if v {
                            Complex::<f64>::from(1.0)
                        } else {
                            Complex::<f64>::from(0.0)
                        }
                    })
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| TransformationError(err.to_string()))?;
        let mut pmat_full = Array2::<Complex<f64>>::zeros((dim, dim));
        component_boundary_indices
            .iter()
            .zip(permutation_matrices)
            .for_each(|((comp_start, comp_end), pmat)| {
                pmat_full
                    .slice_mut(s![*comp_start..*comp_end, *comp_start..*comp_end])
                    .assign(&pmat);
            });

        // tmat = P·T(original basis), which is identical to T(permuted basis)·P.
        // We use T(original basis) since we have passed `perm=None` to
        // `assemble_spinor_rotation_matrices`.
        let tmat = pmat_full.dot(&tmat_full);
        let tmat_t = tmat.t().as_standard_layout().into_owned();
        let tmat_h = if self.complex_symmetric {
            tmat_t.clone()
        } else {
            tmat_t.map(|v| v.conj()).as_standard_layout().into_owned()
        };

        let rdms = self
            .rdms
            .iter()
            .map(|rdm| {
                let n_rest = rdm.len() / dim;
                let mut rdm_2d = rdm
                    .to_shape((dim, n_rest))
                    .map_err(|err| TransformationError(err.to_string()))?
                    .into_owned(); // rdm_2d is now a n × nʳ⁻¹ matrix.

                for _ in 0..(rdm.ndim() / 2) {
                    rdm_2d = rdm_2d
                        .t()
                        .dot(&tmat_t)
                        .into_shape_with_order((dim, n_rest))
                        .map_err(|err| TransformationError(err.to_string()))?;
                }
                for _ in (rdm.ndim() / 2)..rdm.ndim() {
                    rdm_2d = rdm_2d
                        .t()
                        .dot(&tmat_h)
                        .into_shape_with_order((dim, n_rest))
                        .map_err(|err| TransformationError(err.to_string()))?;
                }
                rdm_2d
                    .into_shape_with_order(rdm.raw_dim())
                    .map_err(|err| TransformationError(err.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;

        self.rdms = rdms;

        Ok(self)
    }
}

// =========================
// All structure constraints
// =========================

// -------------------------------
// ComplexConjugationTransformable
// -------------------------------

impl<'a, T, SC, D> ComplexConjugationTransformable for RDM<'a, T, SC, D>
where
    D: Dimension,
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Clone + fmt::Display,
{
    /// Performs a complex conjugation in-place.
    fn transform_cc_mut(&mut self) -> Result<&mut Self, TransformationError> {
        self.rdms
            .iter_mut()
            .for_each(|rdm| rdm.mapv_inplace(|x| x.conj()));
        self.complex_conjugated = !self.complex_conjugated;
        Ok(self)
    }
}
