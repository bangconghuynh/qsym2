//! Implementation of symmetry analysis for RDMs.

use std::fmt;
use std::ops::Mul;

use anyhow::{self, Context, ensure, format_err};
use approx;
use derive_builder::Builder;
use factorial::Factorial;
use itertools::{Itertools, izip};
use log;
use ndarray::{Array, Array1, Array2, Axis, Dimension, Ix2};
use ndarray_einsum::*;
use ndarray_linalg::{
    UPLO,
    eig::Eig,
    eigh::Eigh,
    norm::Norm,
    types::{Lapack, Scalar},
};
use num_complex::{Complex, ComplexFloat};
use num_traits::{Float, NumCast, ToPrimitive, Zero};

use crate::analysis::{
    EigenvalueComparisonMode, Orbit, OrbitIterator, Overlap, RepAnalysis, fn_calc_xmat_complex,
    fn_calc_xmat_real,
};
use crate::angmom::spinor_rotation_3d::StructureConstraint;
use crate::auxiliary::misc::complex_modified_gram_schmidt;
use crate::chartab::chartab_group::CharacterProperties;
use crate::chartab::{DecompositionError, SubspaceDecomposable};
use crate::symmetry::symmetry_element::symmetry_operation::SpecialSymmetryTransformation;
use crate::symmetry::symmetry_group::SymmetryGroupProperties;
use crate::symmetry::symmetry_transformation::{SymmetryTransformable, SymmetryTransformationKind};
use crate::target::rdm::RDM;

// =======
// Overlap
// =======

/// Computes xᵀ (M ⊗ ⋯ ⊗ M) y, with one metric M for each primed or unprimed particle.
///
/// The metric is always a two-centre overlap tensor, because the overlap between two $`n`$-RDMs
/// involves each primed or unprimed coordinate exactly twice.
fn contract_rdm<T, D>(
    metric: &Array2<T>,
    complex_symmetric: bool,
    x: &Array<T, D>,
    y: &Array<T, D>,
) -> Result<T, anyhow::Error>
where
    T: Lapack + ComplexFloat,
    D: Dimension,
{
    let r = y.ndim() / 2;
    let n = y.shape()[0];
    let n_rest = y.len() / n;

    // Standard layout is required so that the results of `dot` below can be reshaped.
    let metric_t = metric.t().as_standard_layout().into_owned();
    let metric_h = if complex_symmetric {
        metric_t.clone()
    } else {
        metric_t.map(|v| ComplexFloat::conj(*v))
    };

    let mut y_2d = y.to_shape((n, n_rest))?.into_owned();
    for i in 0..(2 * r) {
        let mat = if i < r { &metric_t } else { &metric_h };
        y_2d = y_2d.t().dot(mat).into_shape_with_order((n, n_rest))?;
    }
    Ok(x.iter()
        .zip(y_2d.iter())
        .fold(T::zero(), |acc, (&a, &b)| acc + a * b))
}

impl<'a, T, SC, D> Overlap<T, Ix2> for RDM<'a, T, SC, D>
where
    T: Lapack
        + ComplexFloat<Real = <T as Scalar>::Real>
        + fmt::Debug
        + Mul<<T as ComplexFloat>::Real, Output = T>,
    <T as ComplexFloat>::Real: fmt::Debug
        + approx::RelativeEq<<T as ComplexFloat>::Real>
        + approx::AbsDiffEq<Epsilon = <T as Scalar>::Real>,
    SC: StructureConstraint + fmt::Display + Clone + PartialEq,
    D: Dimension,
{
    fn complex_symmetric(&self) -> bool {
        self.complex_symmetric
    }

    /// Computes the overlap between two RDMs.
    ///
    /// When one or both of the RDMs have been acted on by an antiunitary operation, the
    /// correct Hermitian or complex-symmetric metric will be chosen in the evalulation of the
    /// overlap.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `other` have mismatched spin constraints.
    fn overlap(
        &self,
        other: &Self,
        metric: Option<&Array2<T>>,
        metric_h: Option<&Array2<T>>,
    ) -> Result<T, anyhow::Error> {
        ensure!(
            self.structure_constraint == other.structure_constraint,
            "Inconsistent structure constraints between `self` and `other`."
        );
        ensure!(
            self.baos == other.baos,
            "Inconsistent basis angular orders between `self` and `other`."
        );
        ensure!(
            self.rdms.len() == other.rdms.len(),
            "Inconsistent numbers of RDM arrays between `self` and `other`."
        );
        ensure!(
            self.unrestricted_spin_patterns == other.unrestricted_spin_patterns,
            "Inconsistent unrestricted spin patterns between `self` and `other`."
        );

        let sao = metric.ok_or_else(|| {
            format_err!("No atomic-orbital overlap matrix found for RDM overlap calculation.")
        })?;
        let sao_h = metric_h.unwrap_or(sao);

        let r = self
            .rdms()
            .first()
            .map(|rdm| rdm.ndim() / 2)
            .ok_or_else(|| format_err!("No RDM arrays found."))?;
        let implicit_factor = self
            .structure_constraint
            .implicit_factor()?
            .checked_pow(u32::try_from(r)?)
            .ok_or_else(|| format_err!("Overflow in the implicit factor of the RDM overlap."))?;

        // `multiplicities` gives the multiplicity for each spin pattern (i.e. number of
        // duplications under particle permutation). For example:
        //   - αα|αα: 1
        //   - αβ|αβ: 2
        //   - ααβ|ααβ: 3
        //   - ααβ|αβα: 6
        // The general formula is r! /  Π_k m_k!, where r is the rank and m_k is the number of
        // particles sharing the k-th distinct (unconjugated twomj, conjugated twomj) pair.
        // For example, in ααβ|ααβ, the pair (α, α) is shared by particles 1 and 2, while (β, β) is
        // shared only by particle 3.
        let r_factorial = r.factorial();
        let multiplicities = match self.unrestricted_spin_patterns.as_ref() {
            Some(spinss) => spinss
                .iter()
                .map(|spins| {
                    let ms = (0..r).map(|i| (spins[i], spins[i + r])).counts();
                    r_factorial / ms.values().map(|&m| m.factorial()).product::<usize>()
                })
                .collect_vec(),
            None => vec![1; self.rdms.len()],
        }
        .into_iter()
        .map(|m| m * implicit_factor);

        let ov = izip!(self.rdms().iter(), other.rdms().iter(), multiplicities)
            .map(|(s_rdm, o_rdm, m)| {
                let m = <T as NumCast>::from(m)
                    .ok_or_else(|| format_err!("Unable to convert the block multiplicity {m}."))?;
                let ov_b = if self.complex_symmetric() {
                    match (self.complex_conjugated, other.complex_conjugated) {
                        (false, false) => {
                            contract_rdm(&sao_h, self.complex_symmetric, s_rdm, o_rdm)
                        }
                        (true, false) => contract_rdm(&sao, self.complex_symmetric, s_rdm, o_rdm),
                        (false, true) => contract_rdm(
                            &sao.map(|v| v.conj()),
                            self.complex_symmetric,
                            s_rdm,
                            o_rdm,
                        ),
                        (true, true) => contract_rdm(
                            &sao_h.map(|v| v.conj()),
                            self.complex_symmetric,
                            s_rdm,
                            o_rdm,
                        ),
                    }
                } else {
                    match (self.complex_conjugated, other.complex_conjugated) {
                        (false, false) => contract_rdm(
                            &sao,
                            self.complex_symmetric,
                            &s_rdm.map(|v| v.conj()),
                            o_rdm,
                        ),
                        (true, false) => contract_rdm(
                            &sao_h,
                            self.complex_symmetric,
                            &s_rdm.map(|v| v.conj()),
                            o_rdm,
                        ),
                        (false, true) => contract_rdm(
                            &sao_h.map(|v| v.conj()),
                            self.complex_symmetric,
                            &s_rdm.map(|v| v.conj()),
                            o_rdm,
                        ),
                        (true, true) => contract_rdm(
                            &sao.map(|v| v.conj()),
                            self.complex_symmetric,
                            &s_rdm.map(|v| v.conj()),
                            o_rdm,
                        ),
                    }
                }?;
                Ok::<_, anyhow::Error>(m * ov_b)
            })
            .try_fold(T::zero(), |acc, x| x.map(|x| acc + x))?;

        Ok(ov)
    }

    /// Returns the mathematical definition of the overlap between two RDMs.
    fn overlap_definition(&self) -> String {
        let k = if self.complex_symmetric() { "κ " } else { "" };
        let r = self
            .rdms()
            .first()
            .map(|rdm| rdm.ndim() / 2)
            .expect("No RDM arrays found.");
        format!("⟨{k} ^{r}Γ_1 | ^{r}Γ_2⟩ = ∫ [{k} ^{r}Γ_1(x;x')]* ^{r}Γ_2(x;x') dxdx'")
    }
}

// // ================
// // RDMSymmetryOrbit
// // ================
//
// // -----------------
// // Struct definition
// // -----------------
//
// /// Structure to manage symmetry orbits (*i.e.* orbits generated by symmetry groups) of
// /// RDMs.
// #[derive(Builder, Clone)]
// pub struct RDMSymmetryOrbit<'a, G, T, SC, D>
// where
//     G: SymmetryGroupProperties,
//     T: ComplexFloat + fmt::Debug + Lapack,
//     SC: StructureConstraint + fmt::Display + Clone,
//     D: Dimension,
//     RDM<'a, T, SC, D>: SymmetryTransformable,
// {
//     /// The generating symmetry group.
//     group: &'a G,
//
//     /// The origin RDM of the orbit.
//     origin: &'a RDM<'a, T, SC, D>,
//
//     /// The threshold for determining zero eigenvalues in the orbit overlap matrix.
//     pub(crate) linear_independence_threshold: <T as ComplexFloat>::Real,
//
//     /// The threshold for checking symmetry of the orbit overlap matrix.
//     orbit_overlap_symmetry_threshold: <T as ComplexFloat>::Real,
//
//     /// The threshold for determining if calculated multiplicities in representation analysis are
//     /// integral.
//     integrality_threshold: <T as ComplexFloat>::Real,
//
//     /// The kind of transformation determining the way the symmetry operations in `group` act on
//     /// [`Self::origin`].
//     symmetry_transformation_kind: SymmetryTransformationKind,
//
//     /// The overlap matrix between the symmetry-equivalent densities in the orbit.
//     #[builder(setter(skip), default = "None")]
//     smat: Option<Array2<T>>,
//
//     /// The eigenvalues of the overlap matrix between the symmetry-equivalent densities in
//     /// the orbit.
//     #[builder(setter(skip), default = "None")]
//     pub(crate) smat_eigvals: Option<Array1<T>>,
//
//     /// The $`\mathbf{X}`$ matrix for the overlap matrix between the symmetry-equivalent densities
//     /// in the orbit.
//     ///
//     /// See [`RepAnalysis::xmat`] for further information.
//     #[builder(setter(skip), default = "None")]
//     xmat: Option<Array2<T>>,
//
//     /// An enumerated type specifying the comparison mode for filtering out orbit overlap
//     /// eigenvalues.
//     eigenvalue_comparison_mode: EigenvalueComparisonMode,
// }
