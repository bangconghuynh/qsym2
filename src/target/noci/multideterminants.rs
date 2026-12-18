//! Collections of multi-determinant wavefunctions for non-orthogonal configuration interaction.

use std::collections::HashSet;
use std::fmt::{self, LowerExp};
use std::hash::Hash;
use std::marker::PhantomData;

use anyhow::{ensure, format_err};
use derive_builder::Builder;
use itertools::Itertools;
use log;
use ndarray::{
    Array1, Array2, Array3, ArrayView2, ArrayView4, Axis, Ix1, Ix2, Ix3, ScalarOperand,
    ShapeBuilder,
};
use ndarray_einsum::einsum;
use ndarray_linalg::types::Lapack;
use num_complex::ComplexFloat;
use rayon::prelude::*;

use crate::analysis::Overlap;
use crate::angmom::spinor_rotation_3d::StructureConstraint;
use crate::group::GroupProperties;
use crate::symmetry::symmetry_group::SymmetryGroupProperties;
use crate::symmetry::symmetry_transformation::SymmetryTransformable;
use crate::target::determinant::SlaterDeterminant;
use crate::target::noci::backend::matelem::OrbitMatrix;
use crate::target::noci::backend::matelem::hamiltonian::HamiltonianAO;
use crate::target::noci::backend::matelem::overlap::OverlapAO;
use crate::target::noci::backend::nonortho::{
    calc_lowdin_pairing, calc_o0_matrix_element, calc_transition_density_matrix,
};
use crate::target::noci::basis::{EagerBasis, OrbitBasis};
use crate::target::noci::multideterminant::MultiDeterminant;

use super::basis::Basis;

#[path = "multideterminants_transformation.rs"]
pub(crate) mod multideterminants_transformation;

#[path = "multideterminants_analysis.rs"]
pub(crate) mod multideterminants_analysis;

#[cfg(test)]
#[path = "multideterminants_tests.rs"]
mod multideterminants_tests;

// ------------------
// Struct definitions
// ------------------

/// Structure to manage a collection of multi-determinantal wavefunctions that share the same basis
/// but have different linear combination coefficients.
#[derive(Builder, Clone)]
#[builder(build_fn(validate = "Self::validate"))]
pub struct MultiDeterminants<'a, T, B, SC>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Hash + Eq + fmt::Display,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone,
{
    #[builder(setter(skip), default = "PhantomData")]
    _lifetime: PhantomData<&'a ()>,

    #[builder(setter(skip), default = "PhantomData")]
    _structure_constraint: PhantomData<SC>,

    /// A boolean indicating if inner products involving the wavefunctions in this collection should
    /// be the complex-symmetric bilinear form, rather than the conventional Hermitian sesquilinear
    /// form.
    #[builder(setter(skip), default = "self.complex_symmetric_from_basis()?")]
    complex_symmetric: bool,

    /// A boolean indicating if the wavefunctions in this collection have been acted on by an
    /// antiunitary operation. This is so that the correct metric can be used during overlap
    /// evaluation.
    #[builder(default = "false")]
    complex_conjugated: bool,

    /// The basis of Slater determinants in which the multi-determinantal wavefunctions in this
    /// collection are defined.
    basis: B,

    /// The linear combination coefficients of the elements in the multi-orbit to give the
    /// multi-determinantal wavefunctions in this collection. Each column corresponds to one
    /// multi-determinantal wavefunction.
    coefficients: Array2<T>,

    /// The energies of the multi-determinantal wavefunctions in this collection.
    #[builder(default = "self.default_energies()?")]
    energies: Array1<Result<T, String>>,

    /// The threshold for comparing wavefunctions.
    threshold: <T as ComplexFloat>::Real,
}

// ----------------------
// Struct implementations
// ----------------------

impl<'a, T, B, SC> MultiDeterminantsBuilder<'a, T, B, SC>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Hash + Eq + Clone + fmt::Display,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone,
{
    fn validate(&self) -> Result<(), String> {
        let basis = self.basis.as_ref().ok_or("No basis found.".to_string())?;
        let coefficients = self
            .coefficients
            .as_ref()
            .ok_or("No coefficients found.".to_string())?;

        // number of basis determinants check
        if basis.n_items() != coefficients.nrows() {
            let msg =
                "The number of coefficient rows does not match the number of basis determinants.";
            log::error!("{msg}");
            return Err(msg.to_string());
        }

        // energies check
        if let Some(energies) = self.energies.as_ref() {
            if energies.len() != coefficients.ncols() {
                let msg = "The number of coefficient columns does not match the number of energies provided.";
                log::error!("{msg}");
                return Err(msg.to_string());
            }
        }

        // complex symmetric check
        if basis
            .iter()
            .map(|det_res| det_res.map(|det| det.complex_symmetric()))
            .collect::<Result<HashSet<_>, _>>()
            .map_err(|err| err.to_string())?
            .len()
            != 1
        {
            let msg = "Inconsistent complex-symmetric flag across basis determinants.";
            log::error!("{msg}");
            return Err(msg.to_string());
        }

        // structure constraint check
        if basis
            .iter()
            .map(|det_res| det_res.map(|det| det.structure_constraint().clone()))
            .collect::<Result<HashSet<_>, _>>()
            .map_err(|err| err.to_string())?
            .len()
            != 1
        {
            let msg = "Inconsistent structure constraints across basis determinants.";
            log::error!("{msg}");
            return Err(msg.to_string());
        }

        Ok(())
    }

    /// Retrieves the consistent complex-symmetric flag from the basis determinants.
    fn complex_symmetric_from_basis(&self) -> Result<bool, String> {
        let basis = self.basis.as_ref().ok_or("No basis found.".to_string())?;
        let complex_symmetric_set = basis
            .iter()
            .map(|det_res| det_res.map(|det| det.complex_symmetric()))
            .collect::<Result<HashSet<_>, _>>()
            .map_err(|err| err.to_string())?;
        if complex_symmetric_set.len() == 1 {
            complex_symmetric_set
                .into_iter()
                .next()
                .ok_or("Unable to retrieve the complex-symmetric flag from the basis.".to_string())
        } else {
            Err("Inconsistent complex-symmetric flag across basis determinants.".to_string())
        }
    }

    /// Sets default energies.
    fn default_energies(&self) -> Result<Array1<Result<T, String>>, String> {
        let n_states = self
            .coefficients
            .as_ref()
            .ok_or("No coefficients found.".to_string())?
            .ncols();
        let default_energies = (0..n_states)
            .map(|_| Err("Multi-determinantal wavefunction energy not yet set.".to_string()))
            .collect::<Array1<_>>();
        Ok(default_energies)
    }
}

impl<'a, T, B, SC> MultiDeterminants<'a, T, B, SC>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Hash + Eq + Clone + fmt::Display,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone,
{
    /// Returns a builder to construct a new [`MultiDeterminants`].
    pub fn builder() -> MultiDeterminantsBuilder<'a, T, B, SC> {
        MultiDeterminantsBuilder::default()
    }

    /// Constructs a collection of multi-determinantal wavefunctions from a sequence of individual
    /// multi-determinantal wavefunctions.
    ///
    /// No checks are performed to ensure that the single-determinantal bases are consistent across
    /// all supplied multi-determinantal wavefunctions. Only the basis of the first
    /// multi-determinantal wavefunction will be used.
    ///
    /// # Arguments
    ///
    /// * `mtds` - A sequence of individual multi-determinantal wavefunctions.
    pub fn from_multideterminant_vec(
        mtds: &[&MultiDeterminant<'a, T, B, SC>],
    ) -> Result<MultiDeterminants<'a, T, B, SC>, anyhow::Error> {
        log::warn!(
            "Using basis from the first multi-determinantal wavefunction as the common basis for the collection of multi-determinantal wavefunctions..."
        );
        let nmultidets = mtds.len();
        let dims_set = mtds
            .iter()
            .map(|mtd| mtd.basis().n_items())
            .collect::<HashSet<_>>();
        let dim = if dims_set.len() == 1 {
            dims_set
                .into_iter()
                .next()
                .ok_or_else(|| format_err!("Unable to obtain the unique basis size."))
        } else {
            Err(format_err!(
                "Inconsistent basis sizes across the supplied multi-determinantal wavefunctions."
            ))
        }?;
        let coefficients = Array2::from_shape_vec(
            (dim, nmultidets).f(),
            mtds.iter()
                .flat_map(|mtd| mtd.coefficients())
                .cloned()
                .collect::<Vec<_>>(),
        )
        .map_err(|err| format_err!(err))?;
        let energies = mtds
            .iter()
            .map(|mtd| mtd.energy().cloned().map_err(|err| err.to_owned()))
            .collect::<Array1<_>>();

        let (basis, threshold) = mtds
            .first()
            .map(|mtd| (mtd.basis().clone(), mtd.threshold()))
            .ok_or_else(|| {
                format_err!("Unable to access the first multi-determinantal wavefunction.")
            })?;

        MultiDeterminants::builder()
            .basis(basis)
            .coefficients(coefficients)
            .threshold(threshold)
            .energies(energies)
            .build()
            .map_err(|err| format_err!(err))
    }

    /// Returns the structure constraint of the Slater determinants constituting the
    /// multi-determinantal wavefunctions in the collection.
    pub fn structure_constraint(&self) -> SC {
        self.basis
            .iter()
            .next()
            .expect("No basis determinant found.")
            .expect("No basis determinant found.")
            .structure_constraint()
            .clone()
    }

    /// Returns an iterator over the individual multi-determinantal wavefunctions in this collection.
    pub fn iter(
        &self,
    ) -> impl Iterator<Item = Result<MultiDeterminant<'a, T, B, SC>, anyhow::Error>> + '_ {
        self.coefficients
            .columns()
            .into_iter()
            .zip(self.energies.iter())
            .map(|(c, e)| {
                MultiDeterminant::builder()
                    .complex_conjugated(self.complex_conjugated)
                    .basis(self.basis().clone())
                    .coefficients(c.to_owned())
                    .energy(e.clone())
                    .threshold(self.threshold)
                    .build()
                    .map_err(|err| format_err!(err))
            })
    }
}

impl<'a, T, B, SC> MultiDeterminants<'a, T, B, SC>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Hash + Eq + fmt::Display,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone,
{
    /// Returns the complex-conjugated flag of the multi-determinantal wavefunctions in the
    /// collection.
    pub fn complex_conjugated(&self) -> bool {
        self.complex_conjugated
    }

    /// Returns the complex-symmetric flag of the multi-determinantal wavefunctions in the
    /// collection.
    pub fn complex_symmetric(&self) -> bool {
        self.complex_symmetric
    }

    /// Returns the basis of determinants in which the multi-determinantal wavefunctions in this
    /// collection are defined.
    pub fn basis(&self) -> &B {
        &self.basis
    }

    /// Returns the coefficients of the basis determinants constituting the multi-determinantal
    /// wavefunctions in this collection.
    pub fn coefficients(&self) -> &Array2<T> {
        &self.coefficients
    }

    /// Returns the energies of the multi-determinantal wavefunctions in this collection.
    pub fn energies(&self) -> &Array1<Result<T, String>> {
        &self.energies
    }

    /// Returns the threshold with which multi-determinantal wavefunctions are compared.
    pub fn threshold(&self) -> <T as ComplexFloat>::Real {
        self.threshold
    }

    /// Returns the number of multi-determinantal wavefunctions in this collection.
    pub fn n_states(&self) -> usize {
        self.coefficients().ncols()
    }
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Specific implementations for OrbitBasis
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

impl<'a, T, G, SC> MultiDeterminants<'a, T, OrbitBasis<G, SlaterDeterminant<'a, T, SC>>, SC>
where
    T: ComplexFloat + Lapack,
    G: GroupProperties + Clone,
    SC: StructureConstraint + Hash + Eq + fmt::Display + Clone,
{
    /// Converts this multi-determinantal wavefunction collection with an orbit basis into one with
    /// the equivalent eager basis.
    #[allow(clippy::type_complexity)]
    pub fn to_eager_basis(
        &self,
    ) -> Result<MultiDeterminants<'a, T, EagerBasis<SlaterDeterminant<'a, T, SC>>, SC>, anyhow::Error>
    {
        MultiDeterminants::<T, EagerBasis<SlaterDeterminant<'a, T, SC>>, SC>::builder()
            .complex_conjugated(self.complex_conjugated)
            .basis(self.basis.to_eager()?)
            .coefficients(self.coefficients().clone())
            .energies(self.energies.clone())
            .threshold(self.threshold)
            .build()
            .map_err(|err| format_err!(err))
    }
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Generic implementation for all Basis
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

impl<'a, T, B, SC> MultiDeterminants<'a, T, B, SC>
where
    T: ComplexFloat + Lapack + ScalarOperand + Send + Sync,
    <T as ComplexFloat>::Real: LowerExp + fmt::Display + Sync,
    SC: StructureConstraint + Hash + Eq + Clone + fmt::Display + Sync,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone + Sync,
    SlaterDeterminant<'a, T, SC>: Send + Sync,
{
    /// Calculates the (contravariant) density matrices $`\mathbf{P}_m(\hat{\iota})`$ of all
    /// multi-determinantal wavefunctions in this collection in the AO basis.
    ///
    /// Note that each contravariant density matrix $`\mathbf{P}_m(\hat{\iota})`$ needs to be
    /// converted to the mixed form $`\tilde{\mathbf{P}}(\hat{\iota})`$ given by
    /// ```math
    ///     \tilde{\mathbf{P}}(\hat{\iota}) = \mathbf{P}(\hat{\iota}) \mathbf{S}_{\mathrm{AO}}
    /// ```
    /// before being diagonalised to obtain natural orbitals and their occupation numbers.
    ///
    /// # Arguments
    ///
    /// * `sao` - The atomic-orbital overlap matrix.
    /// * `thresh_offdiag` - Threshold for determining non-zero off-diagonal elements in the
    ///   orbital overlap matrix two Slater determinants during Löwdin pairing.
    /// * `thresh_zeroov` - Threshold for identifying zero Löwdin overlaps.
    ///
    /// # Returns
    ///
    /// Returns a three-dimensional array $`P`$ containing the density matrices of the
    /// multi-determinantal wavefunctions in this collection. The array is indexed $`P_{mij}`$
    /// where $`m`$ is the index for the multi-determinantal wavefunctions in this collection.
    pub fn density_matrices(
        &self,
        sao: &ArrayView2<T>,
        thresh_offdiag: <T as ComplexFloat>::Real,
        thresh_zeroov: <T as ComplexFloat>::Real,
        normalised_wavefunctions: bool,
    ) -> Result<Array3<T>, anyhow::Error> {
        let nao = sao.nrows();
        let dets = self.basis().iter().collect::<Result<Vec<_>, _>>()?;
        let nmultidets = self.coefficients.ncols();
        let sqnorms_denmats_res = dets.iter()
            .zip(self.coefficients().rows())
            .cartesian_product(dets.iter().zip(self.coefficients().rows()))
            .par_bridge()
            .fold(
                || Ok((Array1::<T>::zeros(nmultidets), Array3::<T>::zeros((nmultidets, nao, nao)))),
                |acc_res, ((det_w, c_wm), (det_x, c_xm))| {
                    ensure!(
                        det_w.structure_constraint() == det_x.structure_constraint(),
                        "Inconsistent spin constraints: {} != {}.",
                        det_w.structure_constraint(),
                        det_x.structure_constraint(),
                    );

                    if det_w.complex_symmetric() != det_x.complex_symmetric() {
                        return Err(format_err!(
                            "The `complex_symmetric` booleans of the specified determinants do not match: `det_w` (`{}`) != `det_x` (`{}`).",
                            det_w.complex_symmetric(),
                            det_x.complex_symmetric(),
                        ));
                    }
                    let complex_symmetric = det_w.complex_symmetric();
                    let lowdin_paired_coefficientss = det_w
                        .coefficients()
                        .iter()
                        .zip(det_w.occupations().iter())
                        .zip(det_x.coefficients().iter().zip(det_x.occupations().iter()))
                        .map(|((cw, occw), (cx, occx))| {
                            let occw_indices = occw
                                .iter()
                                .enumerate()
                                .filter_map(|(i, occ_i)| {
                                    if occ_i.abs() >= det_w.threshold() {
                                        Some(i)
                                    } else {
                                        None
                                    }
                                })
                                .collect::<Vec<_>>();
                            let ne_w = occw_indices.len();
                            let cw_occ = cw.select(Axis(1), &occw_indices);
                            let occx_indices = occx
                                .iter()
                                .enumerate()
                                .filter_map(|(i, occ_i)| {
                                    if occ_i.abs() >= det_x.threshold() {
                                        Some(i)
                                    } else {
                                        None
                                    }
                                })
                                .collect::<Vec<_>>();
                            let ne_x = occx_indices.len();
                            ensure!(ne_w == ne_x, "Inconsistent number of electrons: {ne_w} != {ne_x}.");
                            let cx_occ = cx.select(Axis(1), &occx_indices);
                            calc_lowdin_pairing(
                                &cw_occ.view(),
                                &cx_occ.view(),
                                sao,
                                complex_symmetric,
                                thresh_offdiag,
                                thresh_zeroov,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let den_wx = calc_transition_density_matrix(&lowdin_paired_coefficientss, &self.structure_constraint())?;
                    let ov_wx = calc_o0_matrix_element(&lowdin_paired_coefficientss, T::one(), &self.structure_constraint())?;

                    let c_wm = if self.complex_conjugated() {
                        if complex_symmetric { c_wm.map(|v| v.conj()) } else { c_wm.to_owned() }
                    } else if complex_symmetric { c_wm.to_owned() } else { c_wm.map(|v| v.conj()) };
                    let c_xm = if self.complex_conjugated() {
                        c_xm.map(|v| v.conj())
                    } else {
                        c_xm.to_owned()
                    };
                    let den_wx = if self.complex_conjugated() {
                        den_wx.mapv(|v| v.conj())
                    } else {
                        den_wx
                    };
                    acc_res.and_then(|(sqnorm_acc, denmat_acc)| {
                        let ov_wx_m = einsum("m,m->m", &[&c_wm.view(), &c_xm.view()])
                            .map_err(|err| format_err!(err))?
                            .into_dimensionality::<Ix1>()
                            .map_err(|err| format_err!(err))?
                            .mapv(|v| v * ov_wx);
                        let denmat_wx_mij = einsum("ij,m,m->mij", &[&den_wx.view(), &c_wm.view(), &c_xm.view()])
                            .map_err(|err| format_err!(err))?
                            .into_dimensionality::<Ix3>()
                            .map_err(|err| format_err!(err))?;
                        Ok((sqnorm_acc + ov_wx_m, denmat_acc + denmat_wx_mij))
                    })
                },
            )
            .reduce(
                || Ok((Array1::<T>::zeros(nmultidets), Array3::<T>::zeros((nmultidets, nao, nao)))),
                |sqnorms_denmats_res_a: Result<(Array1<T>, Array3<T>), anyhow::Error>, sqnorms_denmats_res_b: Result<(Array1<T>, Array3<T>), anyhow::Error>| {
                    sqnorms_denmats_res_a.and_then(|(sqnorm_acc, denmat_acc)| sqnorms_denmats_res_b.map(|(sqnorm, denmat)| {
                        (
                            sqnorm_acc + sqnorm,
                            denmat_acc + denmat
                        )
                    }))
                }
            );
        sqnorms_denmats_res.and_then(|(sqnorms, denmats)| {
            if normalised_wavefunctions {
                let sqnorms_inv = sqnorms.mapv(|v| T::one() / v);
                einsum("m,mij->mij", &[&sqnorms_inv.view(), &denmats.view()])
                    .map_err(|err| format_err!(err))?
                    .into_dimensionality::<Ix3>()
                    .map_err(|err| format_err!(err))
            } else {
                Ok(denmats)
            }
        })
    }
}

impl<'a, T, G, SC> MultiDeterminants<'a, T, OrbitBasis<G, SlaterDeterminant<'a, T, SC>>, SC>
where
    G: SymmetryGroupProperties + Clone,
    T: ComplexFloat + Lapack + ScalarOperand + Send + Sync,
    <T as ComplexFloat>::Real: LowerExp + fmt::Display + Sync,
    SC: StructureConstraint + Hash + Eq + Clone + fmt::Display + Sync,
    SlaterDeterminant<'a, T, SC>: SymmetryTransformable + Send + Sync,
    for<'b> SlaterDeterminant<'b, T, SC>: Overlap<T, Ix2>,
{
    /// Calculates the energies of the multi-determinantal wavefunctions in the collection.
    ///
    /// # Arguments
    ///
    /// * `sao` - The atomic-orbital overlap matrix.
    /// * `enuc` - The nuclear repulsion energy.
    /// * `onee` - The one-electron integral matrix.
    /// * `twoe` - The optional two-electron integral tensor in physicists' ordering. Either this or
    ///   `get_jk` is required for the energy computation.
    /// * `get_jk` - The optional function callable on a density matrix $`\mathbf{D}`$ to calculate
    ///   the corresponding $`\mathbf{J}`$ and $`\mathbf{K}`$ matrices by contracting with
    ///   appropriate two-electron integrals calculated on-the-fly. Either this or `twoe` is
    ///   required for the energy computation.
    /// * `thresh_offdiag` - Threshold for determining non-zero off-diagonal elements in the
    ///   orbital overlap matrix two Slater determinants during Löwdin pairing.
    /// * `thresh_zeroov` - Threshold for identifying zero Löwdin overlaps.
    /// * `use_cayley_table` - Boolean indicating whether group closure is used in the computation
    ///   the Hamiltonian and overlap matrices between the elements in the orbit basis.
    ///
    /// # Returns
    ///
    /// The computed energies for the multi-determinantal wavefunctions in the collection.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_energies<F>(
        &self,
        sao: ArrayView2<'a, T>,
        enuc: T,
        onee: ArrayView2<'a, T>,
        twoe: Option<ArrayView4<'a, T>>,
        get_jk: Option<F>,
        thresh_offdiag: <T as ComplexFloat>::Real,
        thresh_zeroov: <T as ComplexFloat>::Real,
        use_cayley_table: bool,
    ) -> Result<Array1<Result<T, String>>, anyhow::Error>
    where
        F: Fn(&Array2<T>) -> Result<(Array2<T>, Array2<T>), anyhow::Error> + Clone + Sync,
    {
        let basis = self.basis();
        let overlap_ao = OverlapAO::<T, SC>::builder()
            .sao(sao)
            .build()
            .map_err(|err| format_err!(err))?;
        let hamiltonian_ao = HamiltonianAO::<T, SC, _>::builder()
            .enuc(enuc)
            .onee(onee)
            .twoe(twoe)
            .get_jk(get_jk)
            .build()
            .map_err(|err| format_err!(err))?;
        let smat = overlap_ao.calc_orbit_matrix(
            basis,
            use_cayley_table,
            &sao,
            thresh_offdiag,
            thresh_zeroov,
        )?;
        let hmat = hamiltonian_ao.calc_orbit_matrix(
            basis,
            use_cayley_table,
            &sao,
            thresh_offdiag,
            thresh_zeroov,
        )?;
        let sq_norms = einsum(
            "ij,im,jm->m",
            &[
                &smat.view(),
                &self.coefficients.mapv(ComplexFloat::conj).view(),
                &self.coefficients.view(),
            ],
        )
        .map_err(|err| format_err!(err))?
        .into_dimensionality::<Ix1>()
        .map_err(|err| format_err!(err))?;
        let psi_h_psis = einsum(
            "ij,im,jm->m",
            &[
                &hmat.view(),
                &self.coefficients.mapv(ComplexFloat::conj).view(),
                &self.coefficients.view(),
            ],
        )
        .map_err(|err| format_err!(err))?
        .into_dimensionality::<Ix1>()
        .map_err(|err| format_err!(err))?;

        let energies = psi_h_psis.into_iter().zip(sq_norms).map(|(psi_h_psi, sq_norm)| {
             if ComplexFloat::abs(sq_norm) >= thresh_zeroov {
                Ok(psi_h_psi / sq_norm)
            } else {
                Err(format!(
                    "The multi-determinantal wavefunction has near-zero squared norm: |{sq_norm:+.3e}| < {thresh_zeroov:.3e}."
                ))
            }
        }).collect::<Array1<_>>();

        Ok(energies)
    }
}

// -----
// Debug
// -----
impl<'a, T, B, SC> fmt::Debug for MultiDeterminants<'a, T, B, SC>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Hash + Eq + fmt::Display,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MultiDeterminant collection over {} basis Slater determinants",
            self.coefficients.len(),
        )?;
        Ok(())
    }
}

// -------
// Display
// -------
impl<'a, T, B, SC> fmt::Display for MultiDeterminants<'a, T, B, SC>
where
    T: ComplexFloat + Lapack,
    SC: StructureConstraint + Hash + Eq + fmt::Display,
    B: Basis<Item = SlaterDeterminant<'a, T, SC>> + Clone,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MultiDeterminant collection over {} basis Slater determinants",
            self.coefficients.len(),
        )?;
        Ok(())
    }
}
