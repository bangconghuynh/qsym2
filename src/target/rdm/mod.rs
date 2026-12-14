//! Reduced density matrices in atomic-orbital bases.

use std::collections::HashSet;
use std::fmt;
use std::ops::{Add, Sub};

use derive_builder::Builder;
use itertools::Itertools;
use ndarray::{Array, Dimension};
use ndarray_linalg::types::Lapack;
use num_complex::{Complex, ComplexFloat};
use num_traits::float::{Float, FloatConst};

use crate::angmom::spinor_rotation_3d::StructureConstraint;
use crate::auxiliary::molecule::Molecule;
use crate::basis::ao::BasisAngularOrder;

mod rdm_transformation;

/// Structure to manage reduced density matrices (RDMs) in atomic-orbital bases.
#[derive(Builder, Clone)]
#[builder(build_fn(validate = "Self::validate"))]
pub struct RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display,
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

    /// The array describing this RDM.
    rdm: Array<T, D>,

    /// The threshold for comparing RDMs.
    threshold: <T as ComplexFloat>::Real,
}

impl<'a, T, SC, D> RDMBuilder<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    fn validate(&self) -> Result<(), String> {
        let structcons = self
            .structure_constraint
            .as_ref()
            .ok_or("No structure constraints found.".to_string())?;
        let baos = self
            .baos
            .as_ref()
            .ok_or("No `BasisAngularOrder`s found.".to_string())?;
        let baos_length_check = baos.len() == structcons.n_explicit_comps_per_coefficient_matrix();
        if !baos_length_check {
            log::error!(
                "The number of `BasisAngularOrder`s provided does not match the number of explicit components in the RDM array."
            );
        }

        let nbas_tot = baos.iter().map(|bao| bao.n_funcs()).sum::<usize>();
        let rdm = self.rdm.as_ref().ok_or("No RDM array found.".to_string())?;
        let rdm_shape_check = {
            if !rdm.shape().iter().all(|n| *n == nbas_tot) {
                log::error!(
                    "Unexpected shapes of RDM array: {nbas_tot} expected for each dimension, but {} found.",
                    rdm.shape().into_iter().join("×")
                );
                false
            } else {
                true
            }
        };

        let mol = self.mol.ok_or("No molecule found.".to_string())?;
        let natoms_set = baos.iter().map(|bao| bao.n_atoms()).collect::<HashSet<_>>();
        if natoms_set.len() != 1 {
            return Err("Inconsistent numbers of atoms between `BasisAngularOrder`s of different explicit components.".to_string());
        };
        let n_atoms = natoms_set.iter().next().ok_or_else(|| {
            "Unable to retrieve the number of atoms from the `BasisAngularOrder`s.".to_string()
        })?;
        let natoms_check = mol.atoms.len() == *n_atoms;
        if !natoms_check {
            log::error!(
                "The number of atoms in the molecule does not match the number of local sites in the basis."
            );
        }

        if baos_length_check && rdm_shape_check && natoms_check {
            Ok(())
        } else {
            Err(format!(
                "Slater determinant validation failed:
                    baos_length ({baos_length_check}),
                    rdm_shape ({rdm_shape_check}),
                    natoms ({natoms_check})."
            ))
        }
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
    SC: StructureConstraint + fmt::Display,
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

    /// Returns a shared reference to a vector of coefficient arrays.
    pub fn rdm(&self) -> &Array<T, D> {
        &self.rdm
    }

    /// Returns the threshold with which determinants are compared.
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
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    fn from(value: RDM<'a, T, SC, D>) -> Self {
        RDM {
            structure_constraint: value.structure_constraint,
            rdm: value.rdm.map(Complex::from),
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
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    fn eq(&self, other: &Self) -> bool {
        let thresh = (self.threshold * other.threshold).sqrt();
        let rdm_eq = approx::relative_eq!(
            (&self.rdm - &other.rdm)
                .map(|x| ComplexFloat::abs(*x).powi(2))
                .sum()
                .sqrt(),
            0.0,
            epsilon = thresh,
            max_relative = thresh,
        );
        self.baos == other.baos && self.mol == other.mol && rdm_eq
    }
}

// --
// Eq
// --
impl<'a, T, SC, D> Eq for RDM<'a, T, SC, D>
where
    T: ComplexFloat<Real = f64> + Lapack,
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
}

// -----
// Debug
// -----
impl<'a, T, SC, D> fmt::Debug for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RDM[array of dimensions {}]",
            self.rdm.shape().into_iter().join("×")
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
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RDM[array of dimensions {}]",
            self.rdm.shape().into_iter().join("×")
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
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn add(self, rhs: &RDM<'a, T, SC, D>) -> Self::Output {
        assert_eq!(
            self.rdm.shape(),
            rhs.rdm.shape(),
            "Inconsistent shapes of RDMs between `self` and `rhs`."
        );
        assert_eq!(
            self.baos, rhs.baos,
            "Inconsistent basis angular orders between `self` and `rhs`."
        );
        assert_eq!(
            self.complex_symmetric, rhs.complex_symmetric,
            "Inconsistent complex symmetric flags between `self` and `rhs`."
        );
        RDM {
            structure_constraint: self.structure_constraint,
            rdm: self.rdm + rhs.rdm,
            baos: self.baos,
            mol: self.mol,
            complex_symmetric: self.complex_symmetric,
            complex_conjugated: false,
            threshold: self.threshold,
        }
    }
}

impl<'a, T, SC, D> Add<&'_ RDM<'a, T, SC, D>> for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display,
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
    SC: StructureConstraint + fmt::Display,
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
    SC: StructureConstraint + fmt::Display,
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
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn sub(self, rhs: &RDM<'a, T, SC, D>) -> Self::Output {
        assert_eq!(
            self.rdm.shape(),
            rhs.rdm.shape(),
            "Inconsistent shapes of RDMs between `self` and `rhs`."
        );
        assert_eq!(
            self.baos, rhs.baos,
            "Inconsistent basis angular orders between `self` and `rhs`."
        );
        assert_eq!(
            self.complex_symmetric, rhs.complex_symmetric,
            "Inconsistent complex symmetric flags between `self` and `rhs`."
        );
        RDM {
            structure_constraint: self.structure_constraint,
            rdm: self.rdm - rhs.rdm,
            baos: self.baos,
            mol: self.mol,
            complex_symmetric: self.complex_symmetric,
            complex_conjugated: false,
            threshold: self.threshold,
        }
    }
}

impl<'a, T, SC, D> Sub<&'_ RDM<'a, T, SC, D>> for RDM<'a, T, SC, D>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + fmt::Display,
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
    SC: StructureConstraint + fmt::Display,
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
    SC: StructureConstraint + fmt::Display,
    D: Dimension,
{
    type Output = RDM<'a, T, SC, D>;

    fn sub(self, rhs: RDM<'a, T, SC, D>) -> Self::Output {
        self - &rhs
    }
}
