//! Reduced density matrices in atomic-orbital bases.

use std::collections::HashSet;
use std::fmt;
use std::ops::{Add, Neg, Sub};

use derive_builder::Builder;
use itertools::Itertools;
use ndarray::{Array, Dimension};
use ndarray_linalg::types::Lapack;
use num_complex::{Complex, ComplexFloat};
use num_traits::float::{Float, FloatConst};

use crate::angmom::spinor_rotation_3d::StructureConstraint;
use crate::auxiliary::molecule::Molecule;
use crate::basis::ao::BasisAngularOrder;
use crate::permutation::{Permutation, permute_inplace};

mod rdm_analysis;
mod rdm_transformation;

#[cfg(test)]
mod rdm_tests;

/// Structure to manage reduced density matrices (RDMs) in atomic-orbital bases.
#[derive(Builder, Clone)]
#[builder(build_fn(private, name = "build_unordered", validate = "Self::validate"))]
pub struct RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    /// The structure constraint associated with the array describing this RDM.
    structure_constraint: SC,

    /// The angular order of the basis functions with respect to which the RDM array is
    /// expressed. Each [`BasisAngularOrder`] corresponds to one explicit component in the
    /// RDM array (see [`StructureConstraint::n_explicit_comps_per_coefficient_matrix`]).
    baos: Vec<&'a BasisAngularOrder<'a>>,

    /// A boolean indicating if inner products involving this RDM should be the
    /// complex-symmetric bilinear form, rather than the conventional Hermitian sesquilinear form.
    complex_symmetric: bool,

    /// A boolean indicating if the RDM has been acted on by an antiunitary operation. This is
    /// so that the correct metric can be used during overlap evaluation.
    #[builder(default = "false")]
    complex_conjugated: bool,

    /// The associated molecule.
    mol: &'a Molecule,

    /// The arrays describing this RDM, one for each spin combination. For each array with indices
    /// `ijkl⋯,pqrs⋯`, the first half of the indices correspond to the unconjugated coefficients,
    /// and the second half conjugated coefficients. This means that the number of indices in each
    /// array must be even.
    rdms: Vec<Array<T, D>>,

    /// An optional vector containing the $`2m_j`$ patterns for the unrestricted RDM arrays, one for
    /// each spin combination. Each $`2m_j`$ pattern is in turn a vector containing the
    /// $`(2j, 2m_j)`$ tuples corresponding to the axes of the corresponding RDM block. This is only
    /// required for the unrestricted spin constraint.
    #[builder(default = "None")]
    unrestricted_spin_patterns: Option<Vec<Vec<(u16, i16)>>>,

    /// The threshold for comparing RDMs.
    threshold: <T as ComplexFloat>::Real,
}

impl<'a, T, SC, D> RDMBuilder<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    pub fn build(&self) -> Result<RDM<'a, T, SC, D>, RDMBuilderError> {
        let mut rdm = self.build_unordered()?;
        rdm.reorder_rdms_by_unrestricted_spin_patterns()
            .map_err(|err| RDMBuilderError::from(err.to_string()))?;
        if let Some(spinss) = rdm.unrestricted_spin_patterns.as_ref() {
            if !spinss.iter().all_unique() {
                log::error!("Unrestricted spin patterns are not all unique.");
                return Err(RDMBuilderError::from(
                    "Unrestricted spin patterns are not all unique.".to_string(),
                ));
            }
        }
        Ok(rdm)
    }

    fn validate(&self) -> Result<(), String> {
        let structcons = self
            .structure_constraint
            .as_ref()
            .ok_or("No structure constraints found.".to_string())?;
        let baos = self
            .baos
            .as_ref()
            .ok_or("No `BasisAngularOrder`s found.".to_string())?;

        // baos length check
        if baos.len() != structcons.n_explicit_comps_per_coefficient_matrix() {
            let msg = "The number of `BasisAngularOrder`s provided does not match the number of explicit components in the RDM array.";
            log::error!("{msg}");
            return Err(msg.to_string());
        }

        let nbas_tot = baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
        let rdms = self
            .rdms
            .as_ref()
            .ok_or("No RDM arrays found.".to_string())?;

        // RDM shape checks
        for rdm in rdms.iter() {
            if !rdm.shape().iter().all(|n| *n == nbas_tot) {
                let msg = format!(
                    "Unexpected shapes of RDM array: {nbas_tot} expected for each dimension, but {} found.",
                    rdm.shape().into_iter().join("×")
                );
                log::error!("{msg}");
                return Err(msg);
            } else if rdm.ndim() % 2 != 0 {
                let msg = format!(
                    "Each RDM array must have an even number of dimensions, but {} found.",
                    rdm.ndim()
                );
                log::error!("{msg}");
                return Err(msg);
            }
        }

        // Spin pattern checks
        let unrestricted_spin_patterns = self.unrestricted_spin_patterns.clone().flatten();
        if let Some(spinss) = unrestricted_spin_patterns.as_ref() {
            if structcons.n_coefficient_matrices() == 1 {
                let msg = format!(
                    "No spin patterns should be provided for {structcons} with `n_coefficient_matrices = 1`."
                );
                log::error!("{msg}");
                return Err(msg);
            } else if spinss.len() != rdms.len() {
                let msg = "Inconsistent number of spin patterns and RDM arrays.";
                log::error!("{msg}");
                return Err(msg.to_string());
            } else if !spinss
                .iter()
                .zip(rdms.iter())
                .all(|(spins, rdm)| spins.len() == rdm.ndim())
            {
                let msg = "Some spin patterns do not match the RDM dimensions.";
                log::error!("{msg}");
                return Err(msg.to_string());
            } else if !spinss.iter().all_unique() {
                let msg = "Spin patterns are not all unique.";
                log::error!("{msg}");
                return Err(msg.to_string());
            }
        } else if !(structcons.n_coefficient_matrices() == 1 && rdms.len() == 1) {
            let msg = "Multiple RDM arrays provided or expected, but no spin patterns provided.";
            log::error!("{msg}");
            return Err(msg.to_string());
        };

        // Number of atoms check
        let mol = self.mol.ok_or("No molecule found.".to_string())?;
        let natoms_set = baos.iter().map(|bao| bao.n_atoms()).collect::<HashSet<_>>();
        if natoms_set.len() != 1 {
            let msg = "Inconsistent numbers of atoms between `BasisAngularOrder`s of different explicit components.";
            log::error!("{msg}",);
            return Err(msg.to_string());
        };
        let n_atoms = natoms_set.iter().next().ok_or_else(|| {
            "Unable to retrieve the number of atoms from the `BasisAngularOrder`s.".to_string()
        })?;
        if mol.atoms.len() != *n_atoms {
            let msg = "The number of atoms in the molecule does not match the number of local sites in the basis.";
            log::error!("{msg}");
            return Err(msg.to_string());
        }

        Ok(())
    }
}

impl<'a, T, SC, D> RDM<'a, T, SC, D>
where
    T: ComplexFloat + Clone + Lapack,
    SC: StructureConstraint + Clone + fmt::Display,
    D: Dimension,
{
    /// Returns a builder to construct a new [`RDM`].
    pub fn builder() -> RDMBuilder<'a, T, SC, D> {
        RDMBuilder::default()
    }
}

impl<'a, T, SC, D> RDM<'a, T, SC, D>
where
    T: ComplexFloat + Clone + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    /// Returns the complex-symmetric flag of the RDM.
    pub fn complex_symmetric(&self) -> bool {
        self.complex_symmetric
    }

    /// Returns the complex-conjugated flag of the RDM.
    pub(crate) fn complex_conjugated(&self) -> bool {
        self.complex_conjugated
    }

    /// Returns the constraint imposed on the RDM array.
    pub fn structure_constraint(&self) -> &SC {
        &self.structure_constraint
    }

    /// Returns the basis angular order information of the basis sets in which the coefficients are
    /// expressed.
    pub fn baos(&self) -> &Vec<&'a BasisAngularOrder<'a>> {
        &self.baos
    }

    /// Returns the molecule associated with this Slater determinant.
    pub fn mol(&self) -> &'a Molecule {
        self.mol
    }

    /// Returns a shared reference to a vector of RDM arrays.
    pub fn rdms(&self) -> &Vec<Array<T, D>> {
        &self.rdms
    }

    /// Returns an optional vector containing the $`2m_j`$ patterns for the unrestricted RDM arrays,
    /// one for each spin combination.
    pub fn unrestricted_spin_patterns(&self) -> Option<&Vec<Vec<(u16, i16)>>> {
        self.unrestricted_spin_patterns.as_ref()
    }

    /// Reorders RDM arrays, and permutes axes of each RDM array, so that their unrestricted spin
    /// patterns are in canonical order.
    pub fn reorder_rdms_by_unrestricted_spin_patterns(
        &mut self,
    ) -> Result<&mut Self, anyhow::Error> {
        let Some(spinss) = self.unrestricted_spin_patterns.as_mut() else {
            return Ok(self);
        };

        // For each RDM array, reorder the spin patterns and axes
        spinss
            .iter_mut()
            .zip(self.rdms.iter_mut())
            .map(|(spins, rdm)| {
                let half_dim = spins.len().div_euclid(2);
                let mut unconjugated_indices = (0..half_dim).collect_vec();
                let spins_negj = spins
                    .iter()
                    .map(|&(twoj, twom)| (twoj, -twom))
                    .collect_vec();
                // βαα...|αβα... -> ααβ...|αβα...
                // Particles with the same spin in the unconjugated part will be tie-broken by their
                // spins in the conjugated part.
                unconjugated_indices.sort_by_key(|&i| (spins_negj[i], spins_negj[i + half_dim]));
                let conjugated_indices = unconjugated_indices
                    .iter()
                    .map(|&i| i + half_dim)
                    .collect_vec();
                let indices = unconjugated_indices
                    .into_iter()
                    .chain(conjugated_indices.into_iter())
                    .collect_vec();

                let mut axes_d = D::zeros(rdm.ndim());
                for (j, &i) in indices.iter().enumerate() {
                    axes_d[j] = i;
                }
                let perm = Permutation::from_image(indices)?;
                permute_inplace(spins, &perm);
                rdm.permute_axes(axes_d);
                Ok::<_, anyhow::Error>(())
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Reorder the RDM arrays
        let mut indices = (0..spinss.len()).collect_vec();
        let spinss_negj = spinss
            .iter()
            .map(|spins| {
                spins
                    .iter()
                    .map(|&(twoj, twom)| (twoj, -twom))
                    .collect_vec()
            })
            .collect_vec();
        indices.sort_by_key(|&i| &spinss_negj[i]);
        let perm = Permutation::from_image(indices)?;
        permute_inplace(spinss, &perm);
        permute_inplace(&mut self.rdms, &perm);
        Ok(self)
    }

    /// Returns the threshold with which RDMs are compared.
    pub fn threshold(&self) -> <T as ComplexFloat>::Real {
        self.threshold
    }
}

// =====================
// Trait implementations
// =====================

// ----
// From
// ----
impl<'a, T, SC, D> From<RDM<'a, T, SC, D>> for RDM<'a, Complex<T>, SC, D>
where
    T: Float + FloatConst + Lapack,
    Complex<T>: Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    fn from(value: RDM<'a, T, SC, D>) -> Self {
        RDM {
            structure_constraint: value.structure_constraint,
            rdms: value
                .rdms
                .iter()
                .map(|rdm| rdm.map(Complex::from))
                .collect_vec(),
            unrestricted_spin_patterns: value.unrestricted_spin_patterns.clone(),
            baos: value.baos,
            mol: value.mol,
            complex_symmetric: value.complex_symmetric,
            complex_conjugated: value.complex_conjugated,
            threshold: value.threshold,
        }
    }
}

// ---------
// PartialEq
// ---------
impl<'a, T, SC, D> PartialEq for RDM<'a, T, SC, D>
where
    T: ComplexFloat<Real = f64> + Lapack,
    SC: StructureConstraint + fmt::Display + Clone + PartialEq,
    D: Dimension,
{
    fn eq(&self, other: &Self) -> bool {
        let thresh = (self.threshold * other.threshold).sqrt();
        let spin_patterns_eq = match (
            self.unrestricted_spin_patterns.as_ref(),
            other.unrestricted_spin_patterns.as_ref(),
        ) {
            (None, None) => true,
            (None, Some(_)) | (Some(_), None) => false,
            (Some(s_spinss), Some(o_spinss)) => {
                s_spinss.len() == o_spinss.len()
                    && s_spinss
                        .iter()
                        .zip(o_spinss.iter())
                        .all(|(s_spins, o_spins)| s_spins == o_spins)
            }
        };
        let rdms_eq = self
            .rdms
            .iter()
            .zip(other.rdms.iter())
            .all(|(s_rdm, o_rdm)| {
                approx::relative_eq!(
                    (s_rdm - o_rdm)
                        .map(|x| ComplexFloat::abs(*x).powi(2))
                        .sum()
                        .sqrt(),
                    0.0,
                    epsilon = thresh,
                    max_relative = thresh,
                )
            });
        self.structure_constraint == other.structure_constraint
            && self.baos == other.baos
            && self.mol == other.mol
            && rdms_eq
            && spin_patterns_eq
    }
}

// --
// Eq
// --
impl<'a, T, SC, D> Eq for RDM<'a, T, SC, D>
where
    T: ComplexFloat<Real = f64> + Lapack,
    SC: StructureConstraint + fmt::Display + Clone + PartialEq,
    D: Dimension,
{
}

// -----
// Debug
// -----
impl<'a, T, SC, D> fmt::Debug for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims = self
            .rdms
            .iter()
            .map(|rdm| rdm.shape().into_iter().join("×").to_string())
            .collect_vec();
        write!(
            f,
            "RDM[{} of dimensions {}]",
            if self.rdms.len() == 1 {
                "array"
            } else {
                "arrays"
            },
            dims.into_iter().join(", ")
        )?;
        Ok(())
    }
}

// -------
// Display
// -------
impl<'a, T, SC, D> fmt::Display for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims = self
            .rdms
            .iter()
            .map(|rdm| format!("{}", rdm.shape().into_iter().join("×")))
            .collect_vec();
        write!(
            f,
            "RDM[{} of dimensions {}]",
            if self.rdms.len() == 1 {
                "array"
            } else {
                "arrays"
            },
            dims.into_iter().join(", ")
        )?;
        Ok(())
    }
}

// ---
// Add
// ---
impl<'a, T, SC, D> Add<&'_ RDM<'a, T, SC, D>> for &RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn add(self, rhs: &RDM<'a, T, SC, D>) -> Self::Output {
        assert_eq!(
            self.rdms.len(),
            rhs.rdms.len(),
            "Inconsistent number of RDM arrays between `self` and `rhs`."
        );
        for (s_rdm, o_rdm) in self.rdms.iter().zip(rhs.rdms.iter()) {
            assert_eq!(
                s_rdm.shape(),
                o_rdm.shape(),
                "Inconsistent shape of RDM arrays between `self` and `rhs`."
            );
        }
        assert_eq!(
            self.baos, rhs.baos,
            "Inconsistent basis angular orders between `self` and `rhs`."
        );
        assert_eq!(
            self.complex_symmetric, rhs.complex_symmetric,
            "Inconsistent complex symmetric flags between `self` and `rhs`."
        );
        let spin_patterns = match (
            self.unrestricted_spin_patterns.as_ref(),
            rhs.unrestricted_spin_patterns.as_ref(),
        ) {
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
            (Some(s_spins), Some(o_spins)) => s_spins
                .iter()
                .zip(o_spins.iter())
                .all(|(s_spin, o_spin)| s_spin == o_spin),
        };
        assert!(
            spin_patterns,
            "Inconsistent 2m_j patterns between `self` and `rhs`."
        );
        RDM::builder()
            .structure_constraint(self.structure_constraint.clone())
            .rdms(
                self.rdms
                    .iter()
                    .zip(rhs.rdms.iter())
                    .map(|(s_rdm, o_rdm)| s_rdm + o_rdm)
                    .collect_vec(),
            )
            .unrestricted_spin_patterns(self.unrestricted_spin_patterns.clone())
            .baos(self.baos.clone())
            .mol(self.mol)
            .complex_symmetric(self.complex_symmetric)
            .complex_conjugated(false)
            .threshold(self.threshold)
            .build()
            .expect("Unable to add two RDMs.")
    }
}

impl<'a, T, SC, D> Add<&'_ RDM<'a, T, SC, D>> for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn add(self, rhs: &Self) -> Self::Output {
        &self + rhs
    }
}

impl<'a, T, SC, D> Add<RDM<'a, T, SC, D>> for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl<'a, T, SC, D> Add<RDM<'a, T, SC, D>> for &RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn add(self, rhs: RDM<'a, T, SC, D>) -> Self::Output {
        self + &rhs
    }
}

// ---
// Sub
// ---
impl<'a, T, SC, D> Sub<&'_ RDM<'a, T, SC, D>> for &RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn sub(self, rhs: &RDM<'a, T, SC, D>) -> Self::Output {
        assert_eq!(
            self.rdms.len(),
            rhs.rdms.len(),
            "Inconsistent number of RDM arrays between `self` and `rhs`."
        );
        for (s_rdm, o_rdm) in self.rdms.iter().zip(rhs.rdms.iter()) {
            assert_eq!(
                s_rdm.shape(),
                o_rdm.shape(),
                "Inconsistent shape of RDM arrays between `self` and `rhs`."
            );
        }
        assert_eq!(
            self.baos, rhs.baos,
            "Inconsistent basis angular orders between `self` and `rhs`."
        );
        assert_eq!(
            self.complex_symmetric, rhs.complex_symmetric,
            "Inconsistent complex symmetric flags between `self` and `rhs`."
        );
        let spin_patterns = match (
            self.unrestricted_spin_patterns.as_ref(),
            rhs.unrestricted_spin_patterns.as_ref(),
        ) {
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
            (Some(s_spins), Some(o_spins)) => s_spins
                .iter()
                .zip(o_spins.iter())
                .all(|(s_spin, o_spin)| s_spin == o_spin),
        };
        assert!(
            spin_patterns,
            "Inconsistent 2m_j patterns between `self` and `rhs`."
        );
        RDM::builder()
            .structure_constraint(self.structure_constraint.clone())
            .rdms(
                self.rdms
                    .iter()
                    .zip(rhs.rdms.iter())
                    .map(|(s_rdm, o_rdm)| s_rdm - o_rdm)
                    .collect_vec(),
            )
            .unrestricted_spin_patterns(self.unrestricted_spin_patterns.clone())
            .baos(self.baos.clone())
            .mol(self.mol)
            .complex_symmetric(self.complex_symmetric)
            .complex_conjugated(false)
            .threshold(self.threshold)
            .build()
            .expect("Unable to subtract two RDMs.")
    }
}

impl<'a, T, SC, D> Sub<&'_ RDM<'a, T, SC, D>> for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn sub(self, rhs: &Self) -> Self::Output {
        &self - rhs
    }
}

impl<'a, T, SC, D> Sub<RDM<'a, T, SC, D>> for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl<'a, T, SC, D> Sub<RDM<'a, T, SC, D>> for &RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn sub(self, rhs: RDM<'a, T, SC, D>) -> Self::Output {
        self - &rhs
    }
}

// ---
// Neg
// ---
impl<'a, T, SC, D> Neg for &RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn neg(self) -> Self::Output {
        RDM::builder()
            .structure_constraint(self.structure_constraint.clone())
            .rdms(self.rdms.iter().map(|rdm| -rdm.clone()).collect_vec())
            .unrestricted_spin_patterns(self.unrestricted_spin_patterns.clone())
            .baos(self.baos.clone())
            .mol(self.mol)
            .complex_symmetric(self.complex_symmetric)
            .complex_conjugated(false)
            .threshold(self.threshold)
            .build()
            .expect("Unable to subtract two RDMs.")
    }
}

impl<'a, T, SC, D> Neg for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display + Clone,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn neg(self) -> Self::Output {
        -&self
    }
}
