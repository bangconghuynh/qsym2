//! Implementation of symmetry transformations for RDMs.

use std::collections::HashSet;
use std::fmt;
use std::ops::Mul;

use approx;
use itertools::Itertools;
use nalgebra::Vector3;
use ndarray::{
    Array2, Axis, CowArray, Dimension, LinalgScalar, ScalarOperand, array, concatenate, s,
};
use ndarray_linalg::types::Lapack;
use num_complex::{Complex, ComplexFloat};
use numpy::Ix2;

use crate::angmom::spinor_rotation_3d::{SpinConstraint, SpinOrbitCoupled, StructureConstraint};
use crate::permutation::{IntoPermutation, PermutableCollection, Permutation};
use crate::symmetry::symmetry_element::symmetry_operation::SpecialSymmetryTransformation;
use crate::symmetry::symmetry_element::{RotationGroup, SymmetryElement, SymmetryOperation, TRROT};
use crate::symmetry::symmetry_element_order::ElementOrder;
use crate::symmetry::symmetry_transformation::{
    ComplexConjugationTransformable, DefaultTimeReversalTransformable, SpatialUnitaryTransformable,
    SpinUnitaryTransformable, SymmetryTransformable, TimeReversalTransformable,
    TransformationError, assemble_sh_rotation_3d_matrices, assemble_spinor_rotation_matrices,
    generate_permutation_matrix_by_atoms, permute_array_by_atoms,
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
        let tmatss: Vec<Vec<Array2<T>>> = assemble_sh_rotation_3d_matrices(&self.baos, rmat, perm)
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
                    .for_each(|((shell_start_0, shell_end_0), tmat)| {
                        let shell_start = shell_start_0 + comp_start;
                        let shell_end = shell_end_0 + comp_start;
                        tmat_full
                            .slice_mut(s![shell_start..shell_end, shell_start..shell_end])
                            .assign(&tmat);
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

        let transformation_matrix = tmat_full.dot(&pmat_full);
        let tmat_t = transformation_matrix.t().as_standard_layout().into_owned();

        let n_rest = self.rdm.len() / dim;
        let mut rdm_2d = self
            .rdm
            .to_shape((dim, n_rest))
            .map_err(|err| TransformationError(err.to_string()))?
            .into_owned(); // rdm_2d is now a n × nʳ⁻¹ matrix.

        for _ in 0..self.rdm.ndim() {
            rdm_2d = rdm_2d
                .t()
                .dot(&tmat_t)
                .into_shape_with_order((dim, n_rest))
                .map_err(|err| TransformationError(err.to_string()))?;
        }
        self.rdm = rdm_2d
            .into_shape_with_order(self.rdm.raw_dim())
            .map_err(|err| TransformationError(err.to_string()))?;
        Ok(self)
    }
}
