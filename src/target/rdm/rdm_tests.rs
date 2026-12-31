use std::fmt;

use approx::assert_abs_diff_eq;
use nalgebra::{ComplexField, Vector3};
use ndarray::linalg::kron;
use ndarray::{Array1, Array2, Array3, Array4, Axis, Dimension, Ix4, array, s};
use ndarray_einsum::einsum;
use ndarray_linalg::{Cholesky, Diag, SolveTriangular, UPLO, assert_close_l2};
use num::ToPrimitive;
use num_complex::Complex;

use crate::analysis::Overlap;
use crate::angmom::spinor_rotation_3d::{
    SpinConstraint, SpinOrbitCoupled, StructureConstraint, dmat_angleaxis_gen_double,
};
use crate::auxiliary::atom::{Atom, ElementMap};
use crate::auxiliary::molecule::Molecule;
use crate::basis::ao::{
    BasisAngularOrder, BasisAtom, BasisShell, CartOrder, PureOrder, ShellOrder, SpinorOrder,
    SpinorParticleType,
};
use crate::group::{GroupProperties, UnitaryRepresentedGroup};
use crate::symmetry::symmetry_core::{PreSymmetry, Symmetry};
use crate::symmetry::symmetry_group::SymmetryGroupProperties;
use crate::symmetry::symmetry_transformation::{
    ComplexConjugationTransformable, SpinUnitaryTransformable, SymmetryTransformable,
    TimeReversalTransformable,
};
use crate::target::density::Density;
use crate::target::determinant::SlaterDeterminant;
use crate::target::rdm::RDM;

#[test]
fn test_rdm_construction() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );

    // SOC
    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32e = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(
        &atm_b0,
        &[bs12e.clone(), bs12o.clone(), bs32e.clone(), bs32o.clone()],
    );
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone(), bs32e.clone(), bs32o.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone(), bs12o.clone(), bs32o.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12e.clone(), bs12o.clone(), bs32o.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs12e.clone(), bs32e.clone(), bs32o.clone()]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);

    // -----
    // 1-RDM
    // -----
    // Restricted
    let rdm_1_res_r_arr = Array2::<f64>::from_diag(&Array1::from_iter(
        (0..bao_bf4.n_funcs()).map(|v| v.to_f64().unwrap()),
    ));
    let rdm_1_res_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_res_r_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_res_r_build.is_ok());

    let rdm_1_res_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_res_r_arr])
        .unrestricted_spin_patterns(Some(vec![vec![(1, 1), (1, 1)]]))
        .threshold(1e-14)
        .build();
    assert!(rdm_1_res_r_build.is_err()); // Unnecessary spin patterns

    let rdm_1_res_c_arr = Array2::<Complex<f64>>::from_diag(&Array1::from_iter(
        (0..bao_bf4.n_funcs()).map(|v| Complex::from(v.to_f64().unwrap())),
    ));
    let rdm_1_res_c_build = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_res_c_arr])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_res_c_build.is_ok());

    // Unrestricted
    let rdm_1_unres_aa_r_arr = Array2::<f64>::from_diag(&Array1::from_iter(
        (0..bao_bf4.n_funcs()).map(|v| v.to_f64().unwrap()),
    ));
    let rdm_1_unres_bb_r_arr = -rdm_1_unres_aa_r_arr.clone();
    let rdm_1_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_1_unres_aa_r_arr.clone(),
            rdm_1_unres_bb_r_arr.clone(),
        ])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_unres_r_build.is_err()); // Missing spin patterns
    let rdm_1_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_1_unres_aa_r_arr.clone(),
            rdm_1_unres_bb_r_arr.clone(),
        ])
        .unrestricted_spin_patterns(Some(vec![vec![(1, 1), (1, 1)]]))
        .threshold(1e-14)
        .build();
    assert!(rdm_1_unres_r_build.is_err()); // Insufficient spin patterns
    let rdm_1_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_1_unres_aa_r_arr.clone(),
            rdm_1_unres_bb_r_arr.clone(),
        ])
        .unrestricted_spin_patterns(Some(vec![vec![(1, 1), (1, 1)], vec![(1, -1), (1, -1)]]))
        .threshold(1e-14)
        .build();
    assert!(rdm_1_unres_r_build.is_ok());

    // Generalised
    let rdm_1_gen_r_arr = Array2::<f64>::from_diag(&Array1::from_iter(
        (0..bao_bf4.n_funcs() * 2).map(|v| v.to_f64().unwrap()),
    ));
    let rdm_1_gen_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Generalised(3, true))
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_gen_r_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_gen_r_build.is_err()); // Mismatched numbers of spin spaces
    let rdm_1_gen_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Generalised(2, true))
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_gen_r_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_gen_r_build.is_ok());

    // Spin--orbit-coupled
    let rdm_1_soc_c_arr = Array2::<Complex<f64>>::from_diag(&Array1::from_iter(
        (0..bao_bf4_soc.n_funcs()).map(|v| Complex::from(v.to_f64().unwrap())),
    ));
    let rdm_1_soc_c_build = RDM::builder()
        .structure_constraint(SpinOrbitCoupled::JAdapted(2))
        .baos(vec![&bao_bf4_soc])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_soc_c_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_soc_c_build.is_err()); // Mismatched numbers of components
    let rdm_1_soc_c_build = RDM::builder()
        .structure_constraint(SpinOrbitCoupled::JAdapted(1))
        .baos(vec![&bao_bf4_soc])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_soc_c_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_1_soc_c_build.is_ok());

    // -------
    // odd-RDM
    // -------
    let rdm_odd_res_r_arr = Array3::<f64>::from_shape_fn(
        (bao_bf4.n_funcs(), bao_bf4.n_funcs(), bao_bf4.n_funcs()),
        |(i, j, k)| (i + j + k).to_f64().unwrap(),
    );
    let rdm_odd_res_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_odd_res_r_arr])
        .threshold(1e-14)
        .build();
    assert!(rdm_odd_res_r_build.is_err()); // RDMs must have even dimensions.

    // -----
    // 2-RDM
    // -----
    // Restricted
    let rdm_2_res_r_arr = Array4::<f64>::from_shape_fn(
        (
            bao_bf4.n_funcs(),
            bao_bf4.n_funcs(),
            bao_bf4.n_funcs(),
            bao_bf4.n_funcs(),
        ),
        |(i, j, k, l)| (i + j + k + l).to_f64().unwrap(),
    );
    let rdm_2_res_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_res_r_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_2_res_r_build.is_ok());

    let rdm_2_res_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_res_r_arr])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)], // αα|αα
        ]))
        .threshold(1e-14)
        .build();
    assert!(rdm_2_res_r_build.is_err()); // Unnecessary spin patterns

    // Unrestricted
    let rdm_2_unres_r_arr = |n: usize| {
        Array4::<f64>::from_shape_fn(
            (
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
            ),
            |(i, j, k, l)| (((i * n + j) * n + k) * n + l).to_f64().unwrap(),
        )
    };
    let rdm_2_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(4),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
            vec![(1, -1), (1, 1), (1, -1), (1, 1)],   // βα|βα
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
        ]))
        .threshold(1e-14)
        .build();
    // Non-unique patterns since αβ|αβ is the same as βα|βα under particle exchange
    assert!(rdm_2_unres_r_build.is_err());

    let rdm_2_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, -1), (1, 1)],            // αβ|α
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
        ]))
        .threshold(1e-14)
        .build();
    // Inconsistent patterns and dimensions
    assert!(rdm_2_unres_r_build.is_err());

    let rdm_2_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
        ])
        .threshold(1e-14)
        .build();
    // Missing spin patterns for unrestricted spin constraint
    assert!(rdm_2_unres_r_build.is_err());

    let rdm_2_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(4),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
            vec![(1, 1), (1, -1), (1, -1), (1, 1)],   // αβ|βα
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
        ]))
        .threshold(1e-14)
        .build();
    assert!(rdm_2_unres_r_build.is_ok());

    // Generalised
    let rdm_2_gen_r_arr = Array4::<f64>::from_shape_fn(
        (
            bao_bf4.n_funcs() * 2,
            bao_bf4.n_funcs() * 2,
            bao_bf4.n_funcs() * 2,
            bao_bf4.n_funcs() * 2,
        ),
        |(i, j, k, l)| (i + j + k + l).to_f64().unwrap(),
    );
    let rdm_2_gen_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Generalised(2, true))
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_gen_r_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_2_gen_r_build.is_ok());

    let rdm_2_gen_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Generalised(2, true))
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_gen_r_arr.clone(), rdm_2_gen_r_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_2_gen_r_build.is_err()); // Multiple RDM arrays, but no spin patterns

    let rdm_2_gen_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Generalised(2, true))
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_gen_r_arr.clone(), rdm_2_gen_r_arr])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],   // αα|αα
            vec![(1, 1), (1, -1), (1, 1), (1, -1)], // αβ|αβ
        ]))
        .threshold(1e-14)
        .build();
    // Multiple RDM arrays and spin patterns, but these are not valid for generalised constraint
    assert!(rdm_2_gen_r_build.is_err());

    // Spin--orbit-coupled
    let rdm_2_soc_c_arr = Array4::<Complex<f64>>::from_shape_fn(
        (
            bao_bf4_soc.n_funcs(),
            bao_bf4_soc.n_funcs(),
            bao_bf4_soc.n_funcs(),
            bao_bf4_soc.n_funcs(),
        ),
        |(i, j, k, l)| Complex::from((i + j + k + l).to_f64().unwrap()),
    );
    let rdm_2_soc_c_build = RDM::builder()
        .structure_constraint(SpinOrbitCoupled::JAdapted(2))
        .baos(vec![&bao_bf4_soc])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_soc_c_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_2_soc_c_build.is_err()); // Mismatched numbers of components
    let rdm_2_soc_c_build = RDM::builder()
        .structure_constraint(SpinOrbitCoupled::JAdapted(1))
        .baos(vec![&bao_bf4_soc])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_soc_c_arr.clone()])
        .threshold(1e-14)
        .build();
    assert!(rdm_2_soc_c_build.is_ok());
}

#[test]
fn test_rdm_unrestricted_reordering() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );

    // Unrestricted
    let rdm_2_unres_r_arr = |n: usize| {
        Array4::<f64>::from_shape_fn(
            (
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
            ),
            |(i, j, k, l)| (((i * n + j) * n + k) * n + l).to_f64().unwrap(),
        )
    };
    let rdm_2_unres_r = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(4),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, 1), (1, 1), (1, -1)],    // αα|αβ
            vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();

    // Unrestricted - reordered
    let rdm_2_unres_r_reordered = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(4),
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(2),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
            vec![(1, 1), (1, 1), (1, 1), (1, -1)],    // αα|αβ
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    assert_eq!(rdm_2_unres_r, rdm_2_unres_r_reordered);

    // Unrestricted - false reordered
    let rdm_2_unres_r_false_reordered = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(4),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
            vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, 1), (1, 1), (1, -1)],    // αα|αβ
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    assert_ne!(rdm_2_unres_r, rdm_2_unres_r_false_reordered);

    // Unrestricted - permuted axes
    let rdm_2_unres_r_permuted = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(4),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, 1), (1, -1), (1, 1)],    // αα|βα
            vec![(1, -1), (1, 1), (1, -1), (1, 1)],   // βα|βα
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    assert_close_l2!(
        &rdm_2_unres_r_permuted.rdms()[1],
        &rdm_2_unres_r.rdms()[1].clone().permuted_axes([1, 0, 3, 2]),
        1e-14
    );
    assert_close_l2!(
        &rdm_2_unres_r_permuted.rdms()[2],
        &rdm_2_unres_r.rdms()[2].clone().permuted_axes([1, 0, 3, 2]),
        1e-14
    );
}

#[test]
fn test_rdm_construction_from_slater_determinant() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );

    let det_c_arr = |n: usize, offset: usize| {
        Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
            Complex::new(
                ((3 * i * i + 7 * i * j + 2 * j + offset) % 11)
                    .to_f64()
                    .unwrap(),
                ((5 * i + 4 * j * j + i * j + offset) % 13)
                    .to_f64()
                    .unwrap(),
            ) / 13.0
        })
    };
    let occ = array![1.0, 1.0, 1.0, 0.0, 0.0];

    // ------------
    // Unrestricted
    // ------------
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;
    let a_slice = 0..n1c;
    let b_slice = n1c..n2c;

    for complex_symmetric in [false, true] {
        let det_unres_c = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 29), det_c_arr(n1c, 37)])
            .occupations(&[occ.clone(), occ.clone()])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_unres_c = det_unres_c.to_rdm1().unwrap();
        let rdm2_unres_c = det_unres_c.to_rdm2().unwrap();

        let det_gen_c = det_unres_c.to_generalised();
        let rdm1_gen_c = det_gen_c.to_rdm1().unwrap();
        let rdm2_gen_c = det_gen_c.to_rdm2().unwrap();

        // 1-RDM, α|α
        assert_close_l2!(
            &rdm1_unres_c.rdms()[0],
            &rdm1_gen_c.rdms()[0].slice(s![a_slice.clone(), a_slice.clone()]),
            1e-12
        );

        // 1-RDM, α|β
        assert_close_l2!(
            &Array2::zeros((n1c, n1c)),
            &rdm1_gen_c.rdms()[0].slice(s![a_slice.clone(), b_slice.clone()]),
            1e-12
        );

        // 1-RDM, β|α
        assert_close_l2!(
            &Array2::zeros((n1c, n1c)),
            &rdm1_gen_c.rdms()[0].slice(s![b_slice.clone(), a_slice.clone()]),
            1e-12
        );

        // 1-RDM, β|β
        assert_close_l2!(
            &rdm1_unres_c.rdms()[1],
            &rdm1_gen_c.rdms()[0].slice(s![b_slice.clone(), b_slice.clone()]),
            1e-12
        );

        // 2-RDM, αα|αα
        assert_close_l2!(
            &rdm2_unres_c.rdms()[0],
            &rdm2_gen_c.rdms()[0].slice(s![
                a_slice.clone(),
                a_slice.clone(),
                a_slice.clone(),
                a_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αβ|αβ
        assert_close_l2!(
            &rdm2_unres_c.rdms()[1],
            &rdm2_gen_c.rdms()[0].slice(s![
                a_slice.clone(),
                b_slice.clone(),
                a_slice.clone(),
                b_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αβ|αβ = βα|βα due to particle swap
        assert_close_l2!(
            &rdm2_unres_c.rdms()[1].view().permuted_axes([1, 0, 3, 2]),
            &rdm2_gen_c.rdms()[0].slice(s![
                b_slice.clone(),
                a_slice.clone(),
                b_slice.clone(),
                a_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αβ|βα
        assert_close_l2!(
            &rdm2_unres_c.rdms()[2],
            &rdm2_gen_c.rdms()[0].slice(s![
                a_slice.clone(),
                b_slice.clone(),
                b_slice.clone(),
                a_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αβ|βα = βα|αβ due to particle swap
        assert_close_l2!(
            &rdm2_unres_c.rdms()[2].view().permuted_axes([1, 0, 3, 2]),
            &rdm2_gen_c.rdms()[0].slice(s![
                b_slice.clone(),
                a_slice.clone(),
                a_slice.clone(),
                b_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, ββ|ββ
        assert_close_l2!(
            &rdm2_unres_c.rdms()[3],
            &rdm2_gen_c.rdms()[0].slice(s![
                b_slice.clone(),
                b_slice.clone(),
                b_slice.clone(),
                b_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αα|αβ
        assert_close_l2!(
            &Array4::zeros((n1c, n1c, n1c, n1c)),
            &rdm2_gen_c.rdms()[0].slice(s![
                a_slice.clone(),
                a_slice.clone(),
                a_slice.clone(),
                b_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αα|ββ
        assert_close_l2!(
            &Array4::zeros((n1c, n1c, n1c, n1c)),
            &rdm2_gen_c.rdms()[0].slice(s![
                a_slice.clone(),
                a_slice.clone(),
                b_slice.clone(),
                b_slice.clone()
            ]),
            1e-12
        );

        // 2-RDM, αβ|ββ
        assert_close_l2!(
            &Array4::zeros((n1c, n1c, n1c, n1c)),
            &rdm2_gen_c.rdms()[0].slice(s![
                a_slice.clone(),
                b_slice.clone(),
                b_slice.clone(),
                b_slice.clone()
            ]),
            1e-12
        );
    }
}

#[test]
fn test_rdm_spin_flips() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();

    let dmat_y = array![[0.0, -1.0], [1.0, 0.0]].map(Complex::from);

    // ------
    // 1-RDMs
    // ------
    let rdm_1_unres_r_arr = |n: usize| {
        Array2::<f64>::from_shape_fn((bao_bf4.n_funcs(), bao_bf4.n_funcs()), |(i, j)| {
            ((i * n * n1c + j) * n).to_f64().unwrap()
        })
    };

    // Restricted
    let rdm_1_res_r = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_unres_r_arr(1)])
        .threshold(1e-14)
        .build()
        .unwrap();
    assert!(rdm_1_res_r.transform_spin(&dmat_y).is_err());

    // Unrestricted, α|α & β|β
    let rdm_1_unres_r_aa = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1)], // α|α
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_1_unres_r_bb = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, -1), (1, -1)], // β|β
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();

    let rdm_1_unres_r_aa_sf = rdm_1_unres_r_aa.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_1_unres_r_aa_sf, rdm_1_unres_r_bb);

    let rdm_1_unres_r_bb_sf = rdm_1_unres_r_bb.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_1_unres_r_bb_sf, rdm_1_unres_r_aa);

    // Unrestricted, α|β & β|α
    let rdm_1_unres_r_ab = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, -1)], // α|β
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_1_unres_r_ba = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, -1), (1, 1)], // β|α
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();

    let rdm_1_unres_r_ab_sf = rdm_1_unres_r_ab.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_1_unres_r_ab_sf, -&rdm_1_unres_r_ba);

    let rdm_1_unres_r_ba_sf = rdm_1_unres_r_ba.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_1_unres_r_ba_sf, -&rdm_1_unres_r_ab);

    // Generalised, α|α, β|β, α|β, & β|α
    let mut rdm_1_gen_c_arr = Array2::<Complex<f64>>::zeros((n1c * 2, n1c * 2));
    let mut rdm_1_gen_c_arr_sf = Array2::<Complex<f64>>::zeros((n1c * 2, n1c * 2));

    rdm_1_gen_c_arr
        .slice_mut(s![0..n1c, 0..n1c])
        .assign(&rdm_1_unres_r_arr(1).map(Complex::from)); // α|α
    rdm_1_gen_c_arr
        .slice_mut(s![0..n1c, n1c..(2 * n1c)])
        .assign(&rdm_1_unres_r_arr(2).map(Complex::from)); // α|β
    rdm_1_gen_c_arr
        .slice_mut(s![n1c..(2 * n1c), 0..n1c])
        .assign(&rdm_1_unres_r_arr(3).map(Complex::from)); // β|α
    rdm_1_gen_c_arr
        .slice_mut(s![n1c..(2 * n1c), n1c..(2 * n1c)])
        .assign(&rdm_1_unres_r_arr(4).map(Complex::from)); // β|β

    rdm_1_gen_c_arr_sf
        .slice_mut(s![0..n1c, 0..n1c])
        .assign(&rdm_1_unres_r_arr(4).map(Complex::from)); // β|β
    rdm_1_gen_c_arr_sf
        .slice_mut(s![0..n1c, n1c..(2 * n1c)])
        .assign(&-rdm_1_unres_r_arr(3).map(Complex::from)); // β|α
    rdm_1_gen_c_arr_sf
        .slice_mut(s![n1c..(2 * n1c), 0..n1c])
        .assign(&-rdm_1_unres_r_arr(2).map(Complex::from)); // α|β
    rdm_1_gen_c_arr_sf
        .slice_mut(s![n1c..(2 * n1c), n1c..(2 * n1c)])
        .assign(&rdm_1_unres_r_arr(1).map(Complex::from)); // α|α

    let rdm_1_gen_r = RDM::builder()
        .structure_constraint(SpinConstraint::Generalised(2, false))
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_gen_c_arr])
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_1_gen_r_sf = rdm_1_gen_r.transform_spin(&dmat_y).unwrap();

    assert_close_l2!(&rdm_1_gen_r_sf.rdms()[0], &rdm_1_gen_c_arr_sf, 1e-14);

    // ------
    // 2-RDMs
    // ------
    let rdm_2_unres_r_arr = |n: usize| {
        Array4::<f64>::from_shape_fn(
            (
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
                bao_bf4.n_funcs(),
            ),
            |(i, j, k, l)| (((i * n + j) * n + k) * n + l).to_f64().unwrap(),
        )
    };

    // Unrestricted, αα|αα & ββ|ββ
    let rdm_2_unres_r_aaaa = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)], // αα|αα
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_2_unres_r_bbbb = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();

    let rdm_2_unres_r_aaaa_sf = rdm_2_unres_r_aaaa.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_2_unres_r_aaaa_sf, rdm_2_unres_r_bbbb);

    let rdm_2_unres_r_bbbb_sf = rdm_2_unres_r_bbbb.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_2_unres_r_bbbb_sf, rdm_2_unres_r_aaaa);

    // Unrestricted, αα|αβ & ββ|βα
    let rdm_2_unres_r_aaab = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, -1)], // αα|αβ
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_2_unres_r_bbba = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, -1), (1, -1), (1, -1), (1, 1)], // ββ|βα
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();

    let rdm_2_unres_r_aaab_sf = rdm_2_unres_r_aaab.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_2_unres_r_aaab_sf, -&rdm_2_unres_r_bbba);

    let rdm_2_unres_r_bbba_sf = rdm_2_unres_r_bbba.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_2_unres_r_bbba_sf, -&rdm_2_unres_r_aaab);

    // Unrestricted, αα|αα + ββ|ββ (singlet)
    let rdm_2_unres_r_aaaa_bbbb = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_unres_r_arr(1), rdm_2_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, -1), (1, -1), (1, -1), (1, -1)], // bb|bb
        ]))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_2_unres_r_aaaa_bbbb_sf = rdm_2_unres_r_aaaa_bbbb.transform_spin(&dmat_y).unwrap();
    assert_eq!(rdm_2_unres_r_aaaa_bbbb_sf, rdm_2_unres_r_aaaa_bbbb);
}

#[test]
fn test_rdm_spin_flips_unrestricted_2rdm() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();

    let dmat_y = array![[0.0, -1.0], [1.0, 0.0]].map(Complex::from); // R(πy)
    let dmat_3y = -&dmat_y; // R(3πy)
    let dmat_z = dmat_angleaxis_gen_double(1, 1.0, Vector3::z(), false);

    // All elements are distinct, both within each array and across different values of `n`.
    let rdm_2_unres_r_arr = |n: usize| {
        Array4::<f64>::from_shape_fn((n1c, n1c, n1c, n1c), |(i, j, k, l)| {
            ((((n * n1c + i) * n1c + j) * n1c + k) * n1c + l)
                .to_f64()
                .unwrap()
        })
    };
    let rdm_2_unres_c_arr =
        |n: usize| rdm_2_unres_r_arr(n).map(|v| Complex::new(*v, 1.0 - 0.5 * v));

    let spin_patterns = vec![
        vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
        vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
        vec![(1, 1), (1, -1), (1, -1), (1, 1)],   // αβ|βα
        vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
    ];

    // ----
    // Real
    // ----
    let rdm_2_unres_r = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr(1),
            rdm_2_unres_r_arr(2),
            rdm_2_unres_r_arr(3),
            rdm_2_unres_r_arr(4),
        ])
        .unrestricted_spin_patterns(Some(spin_patterns.clone()))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_2_unres_r_sf = rdm_2_unres_r.transform_spin(&dmat_y).unwrap();

    // The blocks are in the standard order again after the spin flip.
    assert_eq!(
        rdm_2_unres_r_sf.unrestricted_spin_patterns(),
        Some(&spin_patterns)
    );
    // αα|αα <- ββ|ββ
    assert_close_l2!(&rdm_2_unres_r_sf.rdms()[0], &rdm_2_unres_r_arr(4), 1e-14);
    // αβ|αβ <- βα|βα, which is αβ|αβ with the two particles exchanged
    assert_close_l2!(
        &rdm_2_unres_r_sf.rdms()[1],
        &rdm_2_unres_r_arr(2).permuted_axes([1, 0, 3, 2]),
        1e-14
    );
    // αβ|βα <- βα|αβ, which is αβ|βα with the two particles exchanged
    assert_close_l2!(
        &rdm_2_unres_r_sf.rdms()[2],
        &rdm_2_unres_r_arr(3).permuted_axes([1, 0, 3, 2]),
        1e-14
    );
    // ββ|ββ <- αα|αα
    assert_close_l2!(&rdm_2_unres_r_sf.rdms()[3], &rdm_2_unres_r_arr(1), 1e-14);

    // RDMs have even ranks, so R(3πy) = -R(πy) gives the same result as R(πy), and R(πy) applied
    // twice gives back the original RDM.
    assert_eq!(
        rdm_2_unres_r.transform_spin(&dmat_3y).unwrap(),
        rdm_2_unres_r_sf
    );
    assert_eq!(
        rdm_2_unres_r_sf.transform_spin(&dmat_y).unwrap(),
        rdm_2_unres_r
    );

    // -------
    // Complex
    // -------
    let rdm_2_unres_c = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_c_arr(1),
            rdm_2_unres_c_arr(2),
            rdm_2_unres_c_arr(3),
            rdm_2_unres_c_arr(4),
        ])
        .unrestricted_spin_patterns(Some(spin_patterns.clone()))
        .threshold(1e-14)
        .build()
        .unwrap();
    let rdm_2_unres_c_sf = rdm_2_unres_c.transform_spin(&dmat_y).unwrap();

    assert_eq!(
        rdm_2_unres_c_sf.unrestricted_spin_patterns(),
        Some(&spin_patterns)
    );
    // αα|αα <- ββ|ββ
    assert_close_l2!(&rdm_2_unres_c_sf.rdms()[0], &rdm_2_unres_c_arr(4), 1e-14);
    // αβ|αβ <- βα|βα
    assert_close_l2!(
        &rdm_2_unres_c_sf.rdms()[1],
        &rdm_2_unres_c_arr(2).permuted_axes([1, 0, 3, 2]),
        1e-14
    );
    // αβ|βα <- βα|αβ
    assert_close_l2!(
        &rdm_2_unres_c_sf.rdms()[2],
        &rdm_2_unres_c_arr(3).permuted_axes([1, 0, 3, 2]),
        1e-14
    );
    // ββ|ββ <- αα|αα
    assert_close_l2!(&rdm_2_unres_c_sf.rdms()[3], &rdm_2_unres_c_arr(1), 1e-14);

    assert_eq!(
        rdm_2_unres_c.transform_spin(&dmat_3y).unwrap(),
        rdm_2_unres_c_sf
    );
    assert_eq!(
        rdm_2_unres_c_sf.transform_spin(&dmat_y).unwrap(),
        rdm_2_unres_c
    );

    // ---------------------------
    // Unsupported transformations
    // ---------------------------
    // Only identity and spin flips are possible with unrestricted spin constraint.
    assert!(rdm_2_unres_r.transform_spin(&dmat_z).is_err());
    assert!(rdm_2_unres_c.transform_spin(&dmat_z).is_err());

    // Only j = 1/2 is possible with two spin spaces.
    let rdm_2_unres_r_invalid = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_2_unres_r_arr(1)])
        .unrestricted_spin_patterns(Some(vec![vec![(3, 1), (1, 1), (3, 1), (1, 1)]]))
        .threshold(1e-14)
        .build()
        .unwrap();
    assert!(rdm_2_unres_r_invalid.transform_spin(&dmat_y).is_err());
}

#[test]
fn test_rdm_spin_rotations_generalised_2rdm() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;

    let dmat_y = array![[0.0, -1.0], [1.0, 0.0]].map(Complex::from); // R(πy)
    let dmat_y_arb = dmat_angleaxis_gen_double(1, 0.7, Vector3::y(), false); // real
    let dmat_arb = dmat_angleaxis_gen_double(1, 0.7, Vector3::new(1.0, 2.0, 3.0), false); // complex

    let rdm_2_gen_r_arr = Array4::<f64>::from_shape_fn((n2c, n2c, n2c, n2c), |(i, j, k, l)| {
        ((7 * i + 3 * j + 5 * k * l) % 11).to_f64().unwrap()
    });
    let rdm_2_gen_c_arr =
        Array4::<Complex<f64>>::from_shape_fn((n2c, n2c, n2c, n2c), |(i, j, k, l)| {
            Complex::new(
                ((7 * i + 3 * j + 5 * k * l) % 11).to_f64().unwrap(),
                ((i * k + 2 * j + 9 * l) % 13).to_f64().unwrap(),
            )
        });

    // Transforms one axis at a time. The first half of the axes are transformed by U, and the second
    // half by U*.
    let transform_ref =
        |arr: &Array4<Complex<f64>>, tmat: &Array2<Complex<f64>>, complex_symmetric: bool| {
            let tmat_conj = if complex_symmetric {
                tmat.clone()
            } else {
                tmat.map(|v| v.conj())
            };
            let arr = einsum("pi,ijkl->pjkl", &[tmat, arr]).unwrap();
            let arr = einsum("qj,pjkl->pqkl", &[tmat, &arr]).unwrap();
            let arr = einsum("rk,pqkl->pqrl", &[&tmat_conj, &arr]).unwrap();
            einsum("sl,pqrl->pqrs", &[&tmat_conj, &arr])
                .unwrap()
                .into_dimensionality::<Ix4>()
                .unwrap()
        };

    for increasingm in [false, true] {
        // Full transformation matrix in the order of the spin spaces
        let full_tmat = |dmat: &Array2<Complex<f64>>| {
            let dmat_ordered = if increasingm {
                dmat.slice(s![..;-1, ..;-1]).to_owned() // β, α
            } else {
                dmat.clone() // α, β
            };
            kron(&dmat_ordered, &Array2::<Complex<f64>>::eye(n1c))
        };

        for complex_symmetric in [false, true] {
            // ----
            // Real
            // ----
            let rdm_2_gen_r = RDM::builder()
                .structure_constraint(SpinConstraint::Generalised(2, increasingm))
                .baos(vec![&bao_bf4, &bao_bf4])
                .mol(&mol_bf4)
                .complex_symmetric(complex_symmetric)
                .rdms(vec![rdm_2_gen_r_arr.clone()])
                .threshold(1e-14)
                .build()
                .unwrap();
            for dmat in [&dmat_y, &dmat_y_arb] {
                let rdm_2_gen_r_rot = rdm_2_gen_r.transform_spin(dmat).unwrap();
                assert_close_l2!(
                    &rdm_2_gen_r_rot.rdms()[0].map(Complex::from),
                    &transform_ref(
                        &rdm_2_gen_r_arr.map(Complex::from),
                        &full_tmat(dmat),
                        complex_symmetric
                    ),
                    1e-13
                );
            }
            // Complex rotations are not possible with real RDMs.
            assert!(rdm_2_gen_r.transform_spin(&dmat_arb).is_err());

            // -------
            // Complex
            // -------
            let rdm_2_gen_c = RDM::builder()
                .structure_constraint(SpinConstraint::Generalised(2, increasingm))
                .baos(vec![&bao_bf4, &bao_bf4])
                .mol(&mol_bf4)
                .complex_symmetric(complex_symmetric)
                .rdms(vec![rdm_2_gen_c_arr.clone()])
                .threshold(1e-14)
                .build()
                .unwrap();
            for dmat in [&dmat_y, &dmat_y_arb, &dmat_arb] {
                let rdm_2_gen_c_rot = rdm_2_gen_c.transform_spin(dmat).unwrap();
                assert_close_l2!(
                    &rdm_2_gen_c_rot.rdms()[0],
                    &transform_ref(&rdm_2_gen_c_arr, &full_tmat(dmat), complex_symmetric),
                    1e-13
                );
            }
        }
    }
}

#[test]
fn test_rdm_spatial_transformations() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();

    let presym = PreSymmetry::builder()
        .moi_threshold(1e-7)
        .molecule(&mol_bf4)
        .build()
        .unwrap();
    let mut sym = Symmetry::new();
    sym.analyse(&presym, false).unwrap();
    let group = UnitaryRepresentedGroup::from_molecular_symmetry(&sym, None).unwrap();

    let rdm_1_res_r_arr =
        Array2::<f64>::from_shape_fn((n1c, n1c), |(i, j)| ((7 * i + 3 * j) % 5).to_f64().unwrap());
    for complex_symmetric in [false, true] {
        let rdm_1_res_r = RDM::builder()
            .structure_constraint(SpinConstraint::Restricted(2))
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .complex_symmetric(complex_symmetric)
            .rdms(vec![rdm_1_res_r_arr.clone()])
            .threshold(1e-14)
            .build()
            .unwrap();
        let den = Density::<f64>::builder()
            .density_matrix(rdm_1_res_r_arr.clone())
            .bao(&bao_bf4)
            .mol(&mol_bf4)
            .complex_symmetric(complex_symmetric)
            .threshold(1e-14)
            .build()
            .unwrap();

        for op in group.elements().iter() {
            let rdm_1_res_r_op = rdm_1_res_r.sym_transform_spatial(op).unwrap();
            let den_op = den.sym_transform_spatial(op).unwrap();
            assert_close_l2!(den_op.density_matrix(), &rdm_1_res_r_op.rdms()[0], 1e-14);
        }
    }
}

#[test]
fn test_rdm_soc_transformations_with_time_reversal_generalised() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();
    let n2c = n1c * 2;

    let presym = PreSymmetry::builder()
        .moi_threshold(1e-7)
        .molecule(&mol_bf4)
        .build()
        .unwrap();
    let mut sym = Symmetry::new();
    sym.analyse(&presym, true).unwrap();
    let group = UnitaryRepresentedGroup::from_molecular_symmetry(&sym, None)
        .unwrap()
        .to_double_group()
        .unwrap();

    let det_gen_c_arr = |n: usize| {
        let arr = Array2::<Complex<f64>>::from_shape_fn((n2c, 5), |(i, j)| {
            Complex::new(
                ((i * n * n2c + j) * n).to_f64().unwrap(),
                ((i * (n + 1) * n2c + j) * (n + 1)).to_f64().unwrap(),
            )
        });
        let max = arr
            .iter()
            .map(|v| v.abs())
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        arr / max
    };
    let occ = array![1.0, 1.0, 1.0, 1.0, 0.0];

    for complex_symmetric in [false, true] {
        let det_gen_c = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_gen_c_arr(1)])
            .occupations(&[occ.clone()])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm_1_gen_c = det_gen_c.to_rdm1().unwrap();

        for op in group.elements().iter() {
            let rdm_1_gen_c_op = rdm_1_gen_c.sym_transform_spin_spatial(op).unwrap();
            let det_gen_c_op = det_gen_c.sym_transform_spin_spatial(op).unwrap();
            let rdm_1_gen_c_op_ref = det_gen_c_op.to_rdm1().unwrap();
            assert_eq!(rdm_1_gen_c_op, rdm_1_gen_c_op_ref);
        }
    }
}

#[test]
fn test_rdm_soc_transformations_with_time_reversal_jadapted() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let presym = PreSymmetry::builder()
        .moi_threshold(1e-7)
        .molecule(&mol_bf4)
        .build()
        .unwrap();
    let mut sym = Symmetry::new();
    sym.analyse(&presym, true).unwrap();
    let group = UnitaryRepresentedGroup::from_molecular_symmetry(&sym, None)
        .unwrap()
        .to_double_group()
        .unwrap();

    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32e = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(
        &atm_b0,
        &[bs12e.clone(), bs12o.clone(), bs32e.clone(), bs32o.clone()],
    );
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone(), bs32e.clone(), bs32o.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone(), bs12o.clone(), bs32o.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12e.clone(), bs12o.clone(), bs32o.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs12e.clone(), bs32e.clone(), bs32o.clone()]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);
    let n2c = bao_bf4_soc.n_funcs();

    let det_soc_c_arr = |n: usize| {
        let arr = Array2::<Complex<f64>>::from_shape_fn((n2c, 5), |(i, j)| {
            Complex::new(
                ((i * n * n2c + j) * n).to_f64().unwrap(),
                ((i * (n + 1) * n2c + j) * (n + 1)).to_f64().unwrap(),
            )
        });
        let max = arr
            .iter()
            .map(|v| v.abs())
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        arr / max
    };
    let occ = array![1.0, 1.0, 1.0, 0.0, 1.0];
    for complex_symmetric in [false, true] {
        let det_soc_c = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_soc_c_arr(1)])
            .occupations(&[occ.clone()])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm_1_soc_c = det_soc_c.to_rdm1().unwrap();

        for op in group.elements().iter() {
            let rdm_1_soc_c_op = rdm_1_soc_c.sym_transform_spin_spatial(op).unwrap();
            let det_soc_c_op = det_soc_c.sym_transform_spin_spatial(op).unwrap();
            let rdm_1_soc_c_op_ref = det_soc_c_op.to_rdm1().unwrap();
            assert_eq!(rdm_1_soc_c_op, rdm_1_soc_c_op_ref);
        }
    }
}

#[test]
fn test_rdm_time_reversal() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    // -----------
    // Generalised
    // -----------
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();
    let n2c = n1c * 2;

    let det_gen_c_arr = |n: usize| {
        let arr = Array2::<Complex<f64>>::from_shape_fn((n2c, 5), |(i, j)| {
            Complex::new(
                ((i * n * n2c + j) * n).to_f64().unwrap(),
                ((i * (n + 1) * n2c + j) * (n + 1)).to_f64().unwrap(),
            )
        });
        let max = arr
            .iter()
            .map(|v| v.abs())
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        arr / max
    };
    let occ = array![1.0, 0.0, 1.0, 0.0, 1.0];
    for complex_symmetric in [false, true] {
        let det_gen_c = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_gen_c_arr(1)])
            .occupations(&[occ.clone()])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm_1_gen_c = det_gen_c.to_rdm1().unwrap();

        let rdm_1_gen_c_timerev = rdm_1_gen_c.transform_timerev().unwrap();

        let det_gen_c_timerev = det_gen_c.transform_timerev().unwrap();
        let rdm_1_gen_c_timerev_ref = det_gen_c_timerev.to_rdm1().unwrap();
        assert_eq!(rdm_1_gen_c_timerev, rdm_1_gen_c_timerev_ref);
    }

    // -------------------
    // Spin--orbit-coupled
    // -------------------
    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32e = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(
        &atm_b0,
        &[bs12e.clone(), bs12o.clone(), bs32e.clone(), bs32o.clone()],
    );
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone(), bs32e.clone(), bs32o.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone(), bs12o.clone(), bs32o.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12e.clone(), bs12o.clone(), bs32o.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs12e.clone(), bs32e.clone(), bs32o.clone()]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);
    let n2c = bao_bf4_soc.n_funcs();

    let det_soc_c_arr = |n: usize| {
        let arr = Array2::<Complex<f64>>::from_shape_fn((n2c, 5), |(i, j)| {
            Complex::new(
                ((i * n * n2c + j) * n).to_f64().unwrap(),
                ((i * (n + 1) * n2c + j) * (n + 1)).to_f64().unwrap(),
            )
        });
        let max = arr
            .iter()
            .map(|v| v.abs())
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        arr / max
    };
    let occ = array![1.0, 1.0, 1.0, 0.0, 0.0];
    for complex_symmetric in [false, true] {
        let det_soc_c = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_soc_c_arr(1)])
            .occupations(&[occ.clone()])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm_1_soc_c = det_soc_c.to_rdm1().unwrap();

        let rdm_1_soc_c_timerev = rdm_1_soc_c.transform_timerev().unwrap();

        let det_soc_c_timerev = det_soc_c.transform_timerev().unwrap();
        let rdm_1_soc_c_timerev_ref = det_soc_c_timerev.to_rdm1().unwrap();
        assert_eq!(rdm_1_soc_c_timerev, rdm_1_soc_c_timerev_ref);
    }
}

#[test]
fn test_rdm_time_reversal_unrestricted() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let n1c = bao_bf4.n_funcs();

    // ------
    // 1-RDMs
    // ------
    // All elements are distinct, both within each array and across different values of `n`.
    let rdm_1_c_arr = |n: usize| {
        Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
            let v = ((n * n1c + i) * n1c + j).to_f64().unwrap();
            Complex::new(v, 1.0 - 0.5 * v)
        })
    };
    let spin_patterns_1 = vec![
        vec![(1, 1), (1, 1)],   // α|α
        vec![(1, 1), (1, -1)],  // α|β
        vec![(1, -1), (1, 1)],  // β|α
        vec![(1, -1), (1, -1)], // β|β
    ];
    for complex_symmetric in [false, true] {
        let rdm_1_unres_c = RDM::builder()
            .structure_constraint(SpinConstraint::Unrestricted(2, true))
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .complex_symmetric(complex_symmetric)
            .rdms(vec![
                rdm_1_c_arr(1),
                rdm_1_c_arr(2),
                rdm_1_c_arr(3),
                rdm_1_c_arr(4),
            ])
            .unrestricted_spin_patterns(Some(spin_patterns_1.clone()))
            .threshold(1e-14)
            .build()
            .unwrap();
        let rdm_1_unres_c_timerev = rdm_1_unres_c.transform_timerev().unwrap();

        assert_eq!(
            rdm_1_unres_c_timerev.unrestricted_spin_patterns(),
            Some(&spin_patterns_1)
        );
        // α|α <- (β|β)*
        assert_close_l2!(
            &rdm_1_unres_c_timerev.rdms()[0],
            &rdm_1_c_arr(4).map(Complex::conj),
            1e-14
        );
        // α|β <- -(β|α)*
        assert_close_l2!(
            &rdm_1_unres_c_timerev.rdms()[1],
            &-rdm_1_c_arr(3).map(Complex::conj),
            1e-14
        );
        // β|α <- -(α|β)*
        assert_close_l2!(
            &rdm_1_unres_c_timerev.rdms()[2],
            &-rdm_1_c_arr(2).map(Complex::conj),
            1e-14
        );
        // β|β <- (α|α)*
        assert_close_l2!(
            &rdm_1_unres_c_timerev.rdms()[3],
            &rdm_1_c_arr(1).map(Complex::conj),
            1e-14
        );

        // RDMs have even ranks, so time reversal applied twice gives back the original RDM.
        let rdm_1_unres_c_timerev2 = rdm_1_unres_c_timerev.transform_timerev().unwrap();
        assert_eq!(rdm_1_unres_c_timerev2, rdm_1_unres_c);

        // The equality above does not take into account `complex_conjugated`.
        assert!(!rdm_1_unres_c.complex_conjugated());
        assert!(rdm_1_unres_c_timerev.complex_conjugated());
        assert!(!rdm_1_unres_c_timerev2.complex_conjugated());
    }

    // ------
    // 2-RDMs
    // ------
    let rdm_2_c_arr = |n: usize| {
        Array4::<Complex<f64>>::from_shape_fn((n1c, n1c, n1c, n1c), |(i, j, k, l)| {
            let v = ((((n * n1c + i) * n1c + j) * n1c + k) * n1c + l)
                .to_f64()
                .unwrap();
            Complex::new(v, 1.0 - 0.5 * v)
        })
    };
    let spin_patterns_2 = vec![
        vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
        vec![(1, 1), (1, 1), (1, 1), (1, -1)],    // αα|αβ
        vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
        vec![(1, 1), (1, -1), (1, -1), (1, 1)],   // αβ|βα
        vec![(1, -1), (1, -1), (1, 1), (1, -1)],  // ββ|αβ
        vec![(1, -1), (1, -1), (1, -1), (1, -1)], // ββ|ββ
    ];
    for complex_symmetric in [false, true] {
        let rdm_2_unres_c = RDM::builder()
            .structure_constraint(SpinConstraint::Unrestricted(2, true))
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .complex_symmetric(complex_symmetric)
            .rdms(vec![
                rdm_2_c_arr(1),
                rdm_2_c_arr(2),
                rdm_2_c_arr(3),
                rdm_2_c_arr(4),
                rdm_2_c_arr(5),
                rdm_2_c_arr(6),
            ])
            .unrestricted_spin_patterns(Some(spin_patterns_2.clone()))
            .threshold(1e-14)
            .build()
            .unwrap();
        let rdm_2_unres_c_timerev = rdm_2_unres_c.transform_timerev().unwrap();

        assert_eq!(
            rdm_2_unres_c_timerev.unrestricted_spin_patterns(),
            Some(&spin_patterns_2)
        );
        // αα|αα <- (ββ|ββ)*
        assert_close_l2!(
            &rdm_2_unres_c_timerev.rdms()[0],
            &rdm_2_c_arr(6).map(Complex::conj),
            1e-14
        );
        // αα|αβ <- -(ββ|βα)*, which is ββ|αβ with the two particles exchanged
        assert_close_l2!(
            &rdm_2_unres_c_timerev.rdms()[1],
            &-rdm_2_c_arr(5)
                .permuted_axes([1, 0, 3, 2])
                .map(Complex::conj),
            1e-14
        );
        // αβ|αβ <- (βα|βα)*, which is αβ|αβ with the two particles exchanged
        assert_close_l2!(
            &rdm_2_unres_c_timerev.rdms()[2],
            &rdm_2_c_arr(3)
                .permuted_axes([1, 0, 3, 2])
                .map(Complex::conj),
            1e-14
        );
        // αβ|βα <- (βα|αβ)*, which is αβ|βα with the two particles exchanged
        assert_close_l2!(
            &rdm_2_unres_c_timerev.rdms()[3],
            &rdm_2_c_arr(4)
                .permuted_axes([1, 0, 3, 2])
                .map(Complex::conj),
            1e-14
        );
        // ββ|αβ <- -(αα|βα)*, which is αα|αβ with the two particles exchanged
        assert_close_l2!(
            &rdm_2_unres_c_timerev.rdms()[4],
            &-rdm_2_c_arr(2)
                .permuted_axes([1, 0, 3, 2])
                .map(Complex::conj),
            1e-14
        );
        // ββ|ββ <- (αα|αα)*
        assert_close_l2!(
            &rdm_2_unres_c_timerev.rdms()[5],
            &rdm_2_c_arr(1).map(Complex::conj),
            1e-14
        );

        let rdm_2_unres_c_timerev2 = rdm_2_unres_c_timerev.transform_timerev().unwrap();
        assert_eq!(rdm_2_unres_c_timerev2, rdm_2_unres_c);
    }

    // ----------
    // Restricted
    // ----------
    // Time reversal contains a spin flip, which is not possible with restricted spin constraint.
    let rdm_1_res_c = RDM::builder()
        .structure_constraint(SpinConstraint::Restricted(2))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_c_arr(1)])
        .threshold(1e-14)
        .build()
        .unwrap();
    assert!(rdm_1_res_c.transform_timerev().is_err());
}

#[test]
fn test_rdm_transformations_2rdm() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let presym = PreSymmetry::builder()
        .moi_threshold(1e-7)
        .molecule(&mol_bf4)
        .build()
        .unwrap();
    let mut sym = Symmetry::new();
    sym.analyse(&presym, true).unwrap();
    let group = UnitaryRepresentedGroup::from_molecular_symmetry(&sym, None)
        .unwrap()
        .to_double_group()
        .unwrap();
    let ops = [
        group.get_index(2).unwrap(),  // C4(Σ)(+0.000, +0.000, +1.000)
        group.get_index(12).unwrap(), // C2(Σ)(+0.707, +0.707, +0.000)
        group.get_index(18).unwrap(), // S4(Σ)(+0.000, +0.000, +1.000)
        group.get_index(34).unwrap(), // θ·C4(Σ)(+0.000, +0.000, +1.000)
        group.get_index(60).unwrap(), // θ·σv(Σ)(+0.707, +0.707, +0.000)
    ];

    let det_c_arr = |n: usize| {
        Array2::<Complex<f64>>::from_shape_fn((n, 3), |(i, j)| {
            Complex::new(
                ((3 * i * i + 7 * i * j + 2 * j) % 11).to_f64().unwrap(),
                ((5 * i + 4 * j * j + i * j) % 13).to_f64().unwrap(),
            ) / 13.0
        })
    };
    let occ = array![1.0, 1.0, 1.0];

    // -----------
    // Generalised
    // -----------
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let n2c = 2 * bao_bf4.n_funcs();

    for complex_symmetric in [false, true] {
        let det_gen_c = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c)])
            .occupations(&[occ.clone()])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm_2_gen_c = det_gen_c.to_rdm2().unwrap();

        for op in ops.iter() {
            // Spatial
            let rdm_2_gen_c_op = rdm_2_gen_c.sym_transform_spatial(op).unwrap();
            let det_gen_c_op = det_gen_c.sym_transform_spatial(op).unwrap();
            let rdm_2_gen_c_op_ref = det_gen_c_op.to_rdm2().unwrap();
            assert_eq!(rdm_2_gen_c_op, rdm_2_gen_c_op_ref);

            // Spin-spatial
            let rdm_2_gen_c_op = rdm_2_gen_c.sym_transform_spin_spatial(op).unwrap();
            let det_gen_c_op = det_gen_c.sym_transform_spin_spatial(op).unwrap();
            let rdm_2_gen_c_op_ref = det_gen_c_op.to_rdm2().unwrap();
            assert_eq!(rdm_2_gen_c_op, rdm_2_gen_c_op_ref);
        }

        let rdm_2_gen_c_timerev = rdm_2_gen_c.transform_timerev().unwrap();
        let det_gen_c_timerev = det_gen_c.transform_timerev().unwrap();
        let rdm_2_gen_c_timerev_ref = det_gen_c_timerev.to_rdm2().unwrap();
        assert_eq!(rdm_2_gen_c_timerev, rdm_2_gen_c_timerev_ref);
    }

    // -------------------
    // Spin--orbit-coupled
    // -------------------
    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(&atm_b0, &[bs12e.clone(), bs32o]);
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12e.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs12e, bs12o]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);
    let n2c = bao_bf4_soc.n_funcs();

    for complex_symmetric in [false, true] {
        let det_soc_c = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c)])
            .occupations(&[occ.clone()])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm_2_soc_c = det_soc_c.to_rdm2().unwrap();

        for op in ops.iter() {
            let rdm_2_soc_c_op = rdm_2_soc_c.sym_transform_spin_spatial(op).unwrap();
            let det_soc_c_op = det_soc_c.sym_transform_spin_spatial(op).unwrap();
            let rdm_2_soc_c_op_ref = det_soc_c_op.to_rdm2().unwrap();
            assert_eq!(rdm_2_soc_c_op, rdm_2_soc_c_op_ref);
        }

        let rdm_2_soc_c_timerev = rdm_2_soc_c.transform_timerev().unwrap();
        let det_soc_c_timerev = det_soc_c.transform_timerev().unwrap();
        let rdm_2_soc_c_timerev_ref = det_soc_c_timerev.to_rdm2().unwrap();
        assert!(rdm_2_soc_c_timerev.complex_conjugated());
        assert_eq!(rdm_2_soc_c_timerev, rdm_2_soc_c_timerev_ref);
    }
}

#[test]
fn test_rdm_overlap_from_slater_determinant_spin_constraint() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;

    let seed_1c = Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
        Complex::new(
            ((7 * i * i + 11 * i * j + 13 * j) % 17).to_f64().unwrap(),
            ((5 * i + 23 * j * j + 29 * i * j) % 19).to_f64().unwrap(),
        ) / 13.0
    });
    let sao_1c = seed_1c.dot(&seed_1c.t().map(|v| v.conj()));
    let sao_1c_h = (&seed_1c + &seed_1c.t()) / 2.0;

    let mut sao_2c = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c);
    sao_2c.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c);
    let mut sao_2c_h = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c_h.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c_h);
    sao_2c_h.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c_h);

    let det_c_arr =
        |n: usize, offset: usize, sao: &Array2<Complex<f64>>, complex_symmetric: bool| {
            let c = Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
                Complex::new(
                    ((3 * i * i + 7 * i * j + 2 * j + offset) % 11)
                        .to_f64()
                        .unwrap(),
                    ((5 * i + 4 * j * j + i * j + offset) % 13)
                        .to_f64()
                        .unwrap(),
                ) / 13.0
            });
            let norm = if complex_symmetric {
                c.t().dot(sao).dot(&c).diag().map(|v| v.sqrt())
            } else {
                c.t()
                    .map(|v| v.conj())
                    .dot(sao)
                    .dot(&c)
                    .diag()
                    .map(|v| v.sqrt())
            }
            .insert_axis(Axis(0));
            c / norm
        };

    // -----
    // 1-RDM
    // -----
    // 1 electron: ⟨¹Γ_I|¹Γ_J⟩ = |⟨Ψ_I|Ψ_J⟩|² (sesquilinear) or ⟨Ψ_I|Ψ_J⟩² (complex-symmetric)
    for complex_symmetric in [false, true] {
        // ~~~~~~~~~~~~
        // Unrestricted
        // ~~~~~~~~~~~~
        let sao = if complex_symmetric {
            &sao_1c_h
        } else {
            &sao_1c
        };
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao, complex_symmetric),
                det_c_arr(n1c, 37, sao, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 1.0, 0.0, 0.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_unres_c_i = det_unres_c_i.to_rdm1().unwrap();

        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao, complex_symmetric),
                det_c_arr(n1c, 11, sao, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 0.0, 1.0, 0.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_unres_c_j = det_unres_c_j.to_rdm1().unwrap();

        let det_ov = det_unres_c_i
            .overlap(&det_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm1_ov = rdm1_unres_c_i
            .overlap(&rdm1_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm1_ov_t = rdm1_unres_c_j
            .overlap(&rdm1_unres_c_i, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm1_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm1_ov, rdm1_ov_t, epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm1_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm1_ov, rdm1_ov_t.conj(), epsilon = 1e-12);
        };

        // ~~~~~~~~~~~
        // Generalised
        // ~~~~~~~~~~~
        let sao = if complex_symmetric {
            &sao_2c_h
        } else {
            &sao_2c
        };
        let det_gen_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 35, sao, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_gen_c_i = det_gen_c_i.to_rdm1().unwrap();

        let det_gen_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 59, sao, complex_symmetric)])
            .occupations(&[array![1.0, 0.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_gen_c_j = det_gen_c_j.to_rdm1().unwrap();

        let det_ov = det_gen_c_i
            .overlap(&det_gen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm1_ov = rdm1_gen_c_i
            .overlap(&rdm1_gen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm1_ov_t = rdm1_gen_c_j
            .overlap(&rdm1_gen_c_i, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm1_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm1_ov, rdm1_ov_t, epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm1_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm1_ov, rdm1_ov_t.conj(), epsilon = 1e-12);
        };
    }

    // -----
    // 2-RDM
    // -----
    // 2 electrons: ⟨²Γ_I|²Γ_J⟩ = |⟨Ψ_I|Ψ_J⟩|² (sesquilinear) or ⟨Ψ_I|Ψ_J⟩² (complex-symmetric)
    for complex_symmetric in [false, true] {
        // ~~~~~~~~~~
        // Restricted
        // ~~~~~~~~~~
        let sao = if complex_symmetric {
            &sao_1c_h
        } else {
            &sao_1c
        };

        let det_res_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 20, sao, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Restricted(2))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_res_c_i = det_res_c_i.to_rdm2().unwrap();
        let rdm2_resgen_c_i = det_res_c_i.to_generalised().to_rdm2().unwrap();

        let det_res_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 49, sao, complex_symmetric)])
            .occupations(&[array![0.0, 0.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Restricted(2))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_res_c_j = det_res_c_j.to_rdm2().unwrap();
        let rdm2_resgen_c_j = det_res_c_j.to_generalised().to_rdm2().unwrap();

        let det_ov = det_res_c_i
            .overlap(&det_res_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_ov = rdm2_res_c_i
            .overlap(&rdm2_res_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_ov_t = rdm2_res_c_j
            .overlap(&rdm2_res_c_i, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_gen_ov = rdm2_resgen_c_i
            .overlap(&rdm2_resgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm2_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t, epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_gen_ov, det_ov.powi(2), epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm2_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t.conj(), epsilon = 1e-12);
            assert_abs_diff_eq!(
                rdm2_gen_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
        }

        // ~~~~~~~~~~~~
        // Unrestricted
        // ~~~~~~~~~~~~
        let sao = if complex_symmetric {
            &sao_1c_h
        } else {
            &sao_1c
        };

        // αβ
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao, complex_symmetric),
                det_c_arr(n1c, 37, sao, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 1.0, 0.0, 0.0, 0.0],
                array![1.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_unres_c_i = det_unres_c_i.to_rdm2().unwrap();
        let rdm2_unresgen_c_i = det_unres_c_i.to_generalised().to_rdm2().unwrap();

        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao, complex_symmetric),
                det_c_arr(n1c, 11, sao, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 0.0, 1.0, 0.0, 0.0],
                array![0.0, 1.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_unres_c_j = det_unres_c_j.to_rdm2().unwrap();
        let rdm2_unresgen_c_j = det_unres_c_j.to_generalised().to_rdm2().unwrap();

        let det_ov = det_unres_c_i
            .overlap(&det_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_ov = rdm2_unres_c_i
            .overlap(&rdm2_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_ov_t = rdm2_unres_c_j
            .overlap(&rdm2_unres_c_i, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_gen_ov = rdm2_unresgen_c_i
            .overlap(&rdm2_unresgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm2_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t, epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_gen_ov, det_ov.powi(2), epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm2_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t.conj(), epsilon = 1e-12);
            assert_abs_diff_eq!(
                rdm2_gen_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
        };

        // αα
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao, complex_symmetric),
                det_c_arr(n1c, 37, sao, complex_symmetric),
            ])
            .occupations(&[
                array![1.0, 1.0, 0.0, 0.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_unres_c_i = det_unres_c_i.to_rdm2().unwrap();
        let rdm2_unresgen_c_i = det_unres_c_i.to_generalised().to_rdm2().unwrap();

        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao, complex_symmetric),
                det_c_arr(n1c, 11, sao, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 0.0, 1.0, 1.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_unres_c_j = det_unres_c_j.to_rdm2().unwrap();
        let rdm2_unresgen_c_j = det_unres_c_j.to_generalised().to_rdm2().unwrap();

        let det_ov = det_unres_c_i
            .overlap(&det_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_ov = rdm2_unres_c_i
            .overlap(&rdm2_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_ov_t = rdm2_unres_c_j
            .overlap(&rdm2_unres_c_i, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_gen_ov = rdm2_unresgen_c_i
            .overlap(&rdm2_unresgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm2_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t, epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_gen_ov, det_ov.powi(2), epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm2_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t.conj(), epsilon = 1e-12);
            assert_abs_diff_eq!(
                rdm2_gen_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
        };

        // ~~~~~~~~~~~
        // Generalised
        // ~~~~~~~~~~~
        let sao = if complex_symmetric {
            &sao_2c_h
        } else {
            &sao_2c
        };
        let det_gen_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 35, sao, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 1.0, 0.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_gen_c_i = det_gen_c_i.to_rdm2().unwrap();

        let det_gen_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 59, sao, complex_symmetric)])
            .occupations(&[array![1.0, 0.0, 0.0, 0.0, 1.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_gen_c_j = det_gen_c_j.to_rdm2().unwrap();

        let det_ov = det_gen_c_i
            .overlap(&det_gen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm2_ov = rdm2_gen_c_i
            .overlap(&rdm2_gen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm2_ov_t = rdm2_gen_c_j
            .overlap(&rdm2_gen_c_i, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm2_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t, epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm2_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t.conj(), epsilon = 1e-12);
        }
    }
}

#[test]
fn test_rdm_overlap_from_slater_determinant_jadapted() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32e = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(&atm_b0, &[bs12e.clone(), bs32e.clone(), bs32o.clone()]);
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone(), bs32e.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone(), bs32o.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12o.clone(), bs32o.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs12e.clone(), bs32o.clone()]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);
    let n2c = bao_bf4_soc.n_funcs();

    let seed_2c = Array2::<Complex<f64>>::from_shape_fn((n2c, n2c), |(i, j)| {
        Complex::new(
            ((8 * i * i + 16 * i * j + 12 * j) % 19).to_f64().unwrap(),
            ((2 * i + 29 * j * j + 79 * i * j) % 29).to_f64().unwrap(),
        ) / 53.0
    });
    let sao_2c = seed_2c.dot(&seed_2c.t().map(|v| v.conj()));
    let sao_2c_h = (&seed_2c + &seed_2c.t()) / 2.0;

    let det_c_arr =
        |n: usize, offset: usize, sao: &Array2<Complex<f64>>, complex_symmetric: bool| {
            let c = Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
                Complex::new(
                    ((7 * i * i + 9 * i * j + 12 * j + offset) % 21)
                        .to_f64()
                        .unwrap(),
                    ((2 * i + 3 * j * j + i * j + offset) % 83)
                        .to_f64()
                        .unwrap(),
                ) / 44.0
            });
            let norm = if complex_symmetric {
                c.t().dot(sao).dot(&c).diag().map(|v| v.sqrt())
            } else {
                c.t()
                    .map(|v| v.conj())
                    .dot(sao)
                    .dot(&c)
                    .diag()
                    .map(|v| v.sqrt())
            }
            .insert_axis(Axis(0));
            c / norm
        };

    // -----
    // 1-RDM
    // -----
    // 1 electron: ⟨¹Γ_I|¹Γ_J⟩ = |⟨Ψ_I|Ψ_J⟩|² (sesquilinear) or ⟨Ψ_I|Ψ_J⟩² (complex-symmetric)
    for complex_symmetric in [false, true] {
        let sao = if complex_symmetric {
            &sao_2c_h
        } else {
            &sao_2c
        };
        let det_soc_c_i = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c, 29, sao, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_soc_c_i = det_soc_c_i.to_rdm1().unwrap();

        let det_soc_c_j = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c, 49, sao, complex_symmetric)])
            .occupations(&[array![0.0, 0.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_soc_c_j = det_soc_c_j.to_rdm1().unwrap();

        let det_ov = det_soc_c_i
            .overlap(&det_soc_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm1_ov = rdm1_soc_c_i
            .overlap(&rdm1_soc_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm1_ov_t = rdm1_soc_c_j
            .overlap(&rdm1_soc_c_i, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm1_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm1_ov, rdm1_ov_t, epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm1_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm1_ov, rdm1_ov_t.conj(), epsilon = 1e-12);
        };
    }

    // -----
    // 2-RDM
    // -----
    // 2 electrons: ⟨²Γ_I|²Γ_J⟩ = |⟨Ψ_I|Ψ_J⟩|² (sesquilinear) or ⟨Ψ_I|Ψ_J⟩² (complex-symmetric)
    for complex_symmetric in [false, true] {
        let sao = if complex_symmetric {
            &sao_2c_h
        } else {
            &sao_2c
        };

        let det_soc_c_i = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c, 20, sao, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_soc_c_i = det_soc_c_i.to_rdm2().unwrap();

        let det_soc_c_j = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c, 49, sao, complex_symmetric)])
            .occupations(&[array![1.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm2_soc_c_j = det_soc_c_j.to_rdm2().unwrap();

        let det_ov = det_soc_c_i
            .overlap(&det_soc_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm2_ov = rdm2_soc_c_i
            .overlap(&rdm2_soc_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        let rdm2_ov_t = rdm2_soc_c_j
            .overlap(&rdm2_soc_c_i, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();

        if complex_symmetric {
            assert_abs_diff_eq!(rdm2_ov, det_ov.powi(2), epsilon = 1e-12);
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t, epsilon = 1e-12);
        } else {
            assert_abs_diff_eq!(
                rdm2_ov,
                Complex::from(det_ov.abs().powi(2)),
                epsilon = 1e-12
            );
            assert_abs_diff_eq!(rdm2_ov, rdm2_ov_t.conj(), epsilon = 1e-12);
        }
    }
}

#[test]
fn test_rdm_overlap_spin_constraint_consistency() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;

    let seed_1c = Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
        Complex::new(
            ((7 * i * i + 11 * i * j + 13 * j) % 17).to_f64().unwrap(),
            ((5 * i + 23 * j * j + 29 * i * j) % 19).to_f64().unwrap(),
        ) / 13.0
    });
    let sao_1c = seed_1c.dot(&seed_1c.t().map(|v| v.conj()));
    let sao_1c_h = (&seed_1c + &seed_1c.t()) / 2.0;

    let mut sao_2c = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c);
    sao_2c.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c);
    let mut sao_2c_h = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c_h.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c_h);
    sao_2c_h.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c_h);

    let det_c_arr =
        |n: usize, offset: usize, sao: &Array2<Complex<f64>>, complex_symmetric: bool| {
            let c = Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
                Complex::new(
                    ((3 * i * i + 7 * i * j + 2 * j + offset) % 11)
                        .to_f64()
                        .unwrap(),
                    ((5 * i + 4 * j * j + i * j + offset) % 13)
                        .to_f64()
                        .unwrap(),
                ) / 13.0
            });
            let norm = if complex_symmetric {
                c.t().dot(sao).dot(&c).diag().map(|v| v.sqrt())
            } else {
                c.t()
                    .map(|v| v.conj())
                    .dot(sao)
                    .dot(&c)
                    .diag()
                    .map(|v| v.sqrt())
            }
            .insert_axis(Axis(0));
            c / norm
        };

    for complex_symmetric in [false, true] {
        let sao = if complex_symmetric {
            &sao_1c_h
        } else {
            &sao_1c
        };

        // ~~~~~~~~~~
        // Restricted
        // ~~~~~~~~~~
        let det_res_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 19, sao, complex_symmetric)])
            .occupations(&[array![1.0, 1.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Restricted(2))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_res_c_i = det_res_c_i.to_rdm1().unwrap();
        let rdm1_resgen_c_i = det_res_c_i.to_generalised().to_rdm1().unwrap();
        let rdm2_res_c_i = det_res_c_i.to_rdm2().unwrap();
        let rdm2_resgen_c_i = det_res_c_i.to_generalised().to_rdm2().unwrap();

        let det_res_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 49, sao, complex_symmetric)])
            .occupations(&[array![1.0, 0.0, 1.0, 1.0, 0.0]])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Restricted(2))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_res_c_j = det_res_c_j.to_rdm1().unwrap();
        let rdm1_resgen_c_j = det_res_c_j.to_generalised().to_rdm1().unwrap();
        let rdm2_res_c_j = det_res_c_j.to_rdm2().unwrap();
        let rdm2_resgen_c_j = det_res_c_j.to_generalised().to_rdm2().unwrap();

        let rdm1_ov = rdm1_res_c_i
            .overlap(&rdm1_res_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm1_gen_ov = rdm1_resgen_c_i
            .overlap(&rdm1_resgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        assert_abs_diff_eq!(rdm1_ov, rdm1_gen_ov, epsilon = 1e-10);

        let rdm2_ov = rdm2_res_c_i
            .overlap(&rdm2_res_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_gen_ov = rdm2_resgen_c_i
            .overlap(&rdm2_resgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        assert_abs_diff_eq!(rdm2_ov, rdm2_gen_ov, epsilon = 1e-10);

        // ~~~~~~~~~~~~
        // Unrestricted
        // ~~~~~~~~~~~~
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao, complex_symmetric),
                det_c_arr(n1c, 37, sao, complex_symmetric),
            ])
            .occupations(&[
                array![1.0, 1.0, 1.0, 1.0, 0.0],
                array![1.0, 0.0, 1.0, 1.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_unres_c_i = det_unres_c_i.to_rdm1().unwrap();
        let rdm1_unresgen_c_i = det_unres_c_i.to_generalised().to_rdm1().unwrap();
        let rdm2_unres_c_i = det_unres_c_i.to_rdm2().unwrap();
        let rdm2_unresgen_c_i = det_unres_c_i.to_generalised().to_rdm2().unwrap();

        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao, complex_symmetric),
                det_c_arr(n1c, 11, sao, complex_symmetric),
            ])
            .occupations(&[
                array![1.0, 1.0, 1.0, 1.0, 0.0],
                array![0.0, 1.0, 0.0, 1.0, 1.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let rdm1_unres_c_j = det_unres_c_j.to_rdm1().unwrap();
        let rdm1_unresgen_c_j = det_unres_c_j.to_generalised().to_rdm1().unwrap();
        let rdm2_unres_c_j = det_unres_c_j.to_rdm2().unwrap();
        let rdm2_unresgen_c_j = det_unres_c_j.to_generalised().to_rdm2().unwrap();

        let rdm1_ov = rdm1_unres_c_i
            .overlap(&rdm1_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm1_gen_ov = rdm1_unresgen_c_i
            .overlap(&rdm1_unresgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        assert_abs_diff_eq!(rdm1_ov, rdm1_gen_ov, epsilon = 1e-10);

        let rdm2_ov = rdm2_unres_c_i
            .overlap(&rdm2_unres_c_j, Some(&sao_1c), Some(&sao_1c_h))
            .unwrap();
        let rdm2_gen_ov = rdm2_unresgen_c_i
            .overlap(&rdm2_unresgen_c_j, Some(&sao_2c), Some(&sao_2c_h))
            .unwrap();
        assert_abs_diff_eq!(rdm2_ov, rdm2_gen_ov, epsilon = 1e-10);
    }
}

#[test]
fn test_rdm_overlap_normalisation() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );

    // --------------
    // SpinConstraint
    // --------------
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;

    let seed_1c = Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
        Complex::new(
            ((7 * i * i + 11 * i * j + 13 * j) % 17).to_f64().unwrap(),
            ((5 * i + 23 * j * j + 29 * i * j) % 19).to_f64().unwrap(),
        ) / 13.0
    });
    let sao_1c = seed_1c.dot(&seed_1c.t().map(|v| v.conj()));
    let sao_1c_h = (&seed_1c + &seed_1c.t()) / 2.0;

    let mut sao_2c = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c);
    sao_2c.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c);
    let mut sao_2c_h = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c_h.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c_h);
    sao_2c_h.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c_h);

    let det_c_arr =
        |n: usize, offset: usize, sao: &Array2<Complex<f64>>, complex_symmetric: bool| {
            let c = Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
                Complex::new(
                    ((3 * i * i + 7 * i * j + 2 * j + offset) % 11)
                        .to_f64()
                        .unwrap(),
                    ((5 * i + 4 * j * j + i * j + offset) % 13)
                        .to_f64()
                        .unwrap(),
                ) / 13.0
            });
            let norm = if complex_symmetric {
                c.t().dot(sao).dot(&c).diag().map(|v| v.sqrt())
            } else {
                c.t()
                    .map(|v| v.conj())
                    .dot(sao)
                    .dot(&c)
                    .diag()
                    .map(|v| v.sqrt())
            }
            .insert_axis(Axis(0));
            c / norm
        };

    // Orthonormalises the columns of `c` with respect to `sao`. If C† S C = L L†, then
    // C' = C L^{-†} satisfies C'† S C' = I, and C' spans the same space as C.
    let orthonormalise = |c: &Array2<Complex<f64>>, sao: &Array2<Complex<f64>>| {
        let c_h = c.t().mapv(|v| v.conj());
        let mo_ov = c_h.dot(sao).dot(c);
        let l = mo_ov.cholesky(UPLO::Lower).unwrap();
        // L X = C†  ⟹  X = L⁻¹ C† = C'†
        let c_orth_h = l
            .solve_triangular(UPLO::Lower, Diag::NonUnit, &c_h)
            .unwrap();
        c_orth_h.t().mapv(|v| v.conj())
    };

    // ~~~~~~~~~~
    // Restricted
    // ~~~~~~~~~~
    let det_res_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[orthonormalise(&det_c_arr(n1c, 19, &sao_1c, false), &sao_1c)])
        .occupations(&[array![1.0, 1.0, 1.0, 0.0, 0.0]])
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Restricted(2))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let ne = det_res_c_i.nelectrons();
    let rdm1_res_c_i = det_res_c_i.to_rdm1().unwrap();
    let rdm1_resgen_c_i = det_res_c_i.to_generalised().to_rdm1().unwrap();
    let rdm2_res_c_i = det_res_c_i.to_rdm2().unwrap();
    let rdm2_resgen_c_i = det_res_c_i.to_generalised().to_rdm2().unwrap();

    let rdm1_norm = rdm1_res_c_i
        .overlap(&rdm1_res_c_i, Some(&sao_1c), Some(&sao_1c_h))
        .unwrap();
    let rdm1_gen_norm = rdm1_resgen_c_i
        .overlap(&rdm1_resgen_c_i, Some(&sao_2c), Some(&sao_2c_h))
        .unwrap();
    assert_abs_diff_eq!(rdm1_norm, Complex::from(ne), epsilon = 1e-12);
    assert_abs_diff_eq!(rdm1_gen_norm, Complex::from(ne), epsilon = 1e-12);

    let rdm2_norm = rdm2_res_c_i
        .overlap(&rdm2_res_c_i, Some(&sao_1c), Some(&sao_1c_h))
        .unwrap();
    let rdm2_gen_norm = rdm2_resgen_c_i
        .overlap(&rdm2_resgen_c_i, Some(&sao_2c), Some(&sao_2c_h))
        .unwrap();
    assert_abs_diff_eq!(
        rdm2_norm,
        Complex::from(ne * (ne - 1.0) / 2.0),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        rdm2_gen_norm,
        Complex::from(ne * (ne - 1.0) / 2.0),
        epsilon = 1e-12
    );

    // ~~~~~~~~~~~~
    // Unrestricted
    // ~~~~~~~~~~~~
    let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[
            orthonormalise(&det_c_arr(n1c, 29, &sao_1c, false), &sao_1c),
            orthonormalise(&det_c_arr(n1c, 37, &sao_1c, false), &sao_1c),
        ])
        .occupations(&[
            array![1.0, 1.0, 1.0, 1.0, 1.0],
            array![1.0, 0.0, 1.0, 1.0, 0.0],
        ])
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Unrestricted(2, false))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let ne = det_unres_c_i.nelectrons();
    let rdm1_unres_c_i = det_unres_c_i.to_rdm1().unwrap();
    let rdm1_unresgen_c_i = det_unres_c_i.to_generalised().to_rdm1().unwrap();
    let rdm2_unres_c_i = det_unres_c_i.to_rdm2().unwrap();
    let rdm2_unresgen_c_i = det_unres_c_i.to_generalised().to_rdm2().unwrap();

    let rdm1_norm = rdm1_unres_c_i
        .overlap(&rdm1_unres_c_i, Some(&sao_1c), Some(&sao_1c_h))
        .unwrap();
    let rdm1_gen_norm = rdm1_unresgen_c_i
        .overlap(&rdm1_unresgen_c_i, Some(&sao_2c), Some(&sao_2c_h))
        .unwrap();
    assert_abs_diff_eq!(rdm1_norm, Complex::from(ne), epsilon = 1e-12);
    assert_abs_diff_eq!(rdm1_gen_norm, Complex::from(ne), epsilon = 1e-12);

    let rdm2_norm = rdm2_unres_c_i
        .overlap(&rdm2_unres_c_i, Some(&sao_1c), Some(&sao_1c_h))
        .unwrap();
    let rdm2_gen_norm = rdm2_unresgen_c_i
        .overlap(&rdm2_unresgen_c_i, Some(&sao_2c), Some(&sao_2c_h))
        .unwrap();
    assert_abs_diff_eq!(
        rdm2_norm,
        Complex::from(ne * (ne - 1.0) / 2.0),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        rdm2_gen_norm,
        Complex::from(ne * (ne - 1.0) / 2.0),
        epsilon = 1e-12
    );

    // ~~~
    // SOC
    // ~~~
    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32e = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(
        &atm_b0,
        &[bs12e.clone(), bs12o.clone(), bs32e.clone(), bs32o.clone()],
    );
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone(), bs32o.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone(), bs12o.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12o.clone(), bs32o.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs32e.clone(), bs32o.clone()]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);
    let n2c = bao_bf4_soc.n_funcs();

    let seed_2c = Array2::<Complex<f64>>::from_shape_fn((n2c, n2c), |(i, j)| {
        Complex::new(
            ((7 * i * i + 11 * i * j + 13 * j) % 17).to_f64().unwrap(),
            ((5 * i + 23 * j * j + 29 * i * j) % 19).to_f64().unwrap(),
        ) / 13.0
    });
    let sao_2c = seed_2c.dot(&seed_2c.t().map(|v| v.conj()));
    let sao_2c_h = (&seed_2c + &seed_2c.t()) / 2.0;

    let det_soc_c_i = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
        .coefficients(&[orthonormalise(&det_c_arr(n2c, 25, &sao_2c, false), &sao_2c)])
        .occupations(&[array![1.0, 1.0, 1.0, 0.0, 0.0]])
        .baos(vec![&bao_bf4_soc])
        .mol(&mol_bf4)
        .structure_constraint(SpinOrbitCoupled::JAdapted(1))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let ne = det_soc_c_i.nelectrons();
    let rdm1_soc_c_i = det_soc_c_i.to_rdm1().unwrap();
    let rdm2_soc_c_i = det_soc_c_i.to_rdm2().unwrap();

    let rdm1_norm = rdm1_soc_c_i
        .overlap(&rdm1_soc_c_i, Some(&sao_2c), Some(&sao_2c_h))
        .unwrap();
    assert_abs_diff_eq!(rdm1_norm, Complex::from(ne), epsilon = 1e-12);

    let rdm2_norm = rdm2_soc_c_i
        .overlap(&rdm2_soc_c_i, Some(&sao_2c), Some(&sao_2c_h))
        .unwrap();
    assert_abs_diff_eq!(
        rdm2_norm,
        Complex::from(ne * (ne - 1.0) / 2.0),
        epsilon = 1e-12
    );
}

/// Checks the overlap between the RDMs of `det_i` and `det_j` for all four combinations of complex
/// conjugation of the two determinants.
///
/// Each determinant must contain exactly as many electrons as the rank of the RDMs generated by
/// `to_rdm`, so that ⟨ʳΓ_I|ʳΓ_J⟩ = |⟨Ψ_I|Ψ_J⟩|² (sesquilinear) or ⟨Ψ_I|Ψ_J⟩² (complex-symmetric).
fn check_rdm_overlap_cc<'a, SC, D, F>(
    det_i: &SlaterDeterminant<'a, Complex<f64>, SC>,
    det_j: &SlaterDeterminant<'a, Complex<f64>, SC>,
    to_rdm: F,
    sao: &Array2<Complex<f64>>,
    sao_h: &Array2<Complex<f64>>,
) where
    SC: StructureConstraint + Clone + Eq + fmt::Display,
    D: Dimension,
    F: Fn(&SlaterDeterminant<'a, Complex<f64>, SC>) -> RDM<'a, Complex<f64>, SC, D>,
{
    let complex_symmetric = det_i.complex_symmetric();
    for (cc_i, cc_j) in [(false, false), (true, false), (false, true), (true, true)] {
        let det_i_cc = if cc_i {
            det_i.transform_cc().unwrap()
        } else {
            det_i.clone()
        };
        let det_j_cc = if cc_j {
            det_j.transform_cc().unwrap()
        } else {
            det_j.clone()
        };
        let rdm_i = to_rdm(&det_i_cc);
        let rdm_j = to_rdm(&det_j_cc);

        // `complex_conjugated` is carried over from the determinants.
        assert_eq!(rdm_i.complex_conjugated(), cc_i);
        assert_eq!(rdm_j.complex_conjugated(), cc_j);

        // Complex conjugation commutes with RDM construction.
        if cc_i {
            let rdm_i_alt = to_rdm(det_i).transform_cc().unwrap();
            assert!(rdm_i_alt.complex_conjugated());
            assert_eq!(rdm_i, rdm_i_alt);
        }

        let det_ov = det_i_cc.overlap(&det_j_cc, Some(sao), Some(sao_h)).unwrap();
        let rdm_ov = rdm_i.overlap(&rdm_j, Some(sao), Some(sao_h)).unwrap();
        let rdm_ov_t = rdm_j.overlap(&rdm_i, Some(sao), Some(sao_h)).unwrap();
        if complex_symmetric {
            assert_abs_diff_eq!(rdm_ov, det_ov.powi(2), epsilon = 1e-10);
            assert_abs_diff_eq!(rdm_ov, rdm_ov_t, epsilon = 1e-10);
        } else {
            assert_abs_diff_eq!(rdm_ov, Complex::from(det_ov.abs().powi(2)), epsilon = 1e-10);
            assert_abs_diff_eq!(rdm_ov, rdm_ov_t.conj(), epsilon = 1e-10);
        }
    }
}

#[test]
fn test_rdm_overlap_complex_conjugation() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );

    let det_c_arr =
        |n: usize, offset: usize, sao: &Array2<Complex<f64>>, complex_symmetric: bool| {
            let c = Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
                Complex::new(
                    ((3 * i * i + 7 * i * j + 2 * j + offset) % 11)
                        .to_f64()
                        .unwrap(),
                    ((5 * i + 4 * j * j + i * j + offset) % 13)
                        .to_f64()
                        .unwrap(),
                ) / 13.0
            });
            let norm = if complex_symmetric {
                c.t().dot(sao).dot(&c).diag().map(|v| v.sqrt())
            } else {
                c.t()
                    .map(|v| v.conj())
                    .dot(sao)
                    .dot(&c)
                    .diag()
                    .map(|v| v.sqrt())
            }
            .insert_axis(Axis(0));
            c / norm
        };

    // --------------
    // SpinConstraint
    // --------------
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p, bsp_c]);

    let bao_bf4 = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3]);
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;

    let seed_1c = Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
        Complex::new(
            ((7 * i * i + 11 * i * j + 13 * j) % 17).to_f64().unwrap(),
            ((5 * i + 23 * j * j + 29 * i * j) % 19).to_f64().unwrap(),
        ) / 13.0
    });
    let sao_1c = seed_1c.dot(&seed_1c.t().map(|v| v.conj()));
    let sao_1c_h = (&seed_1c + &seed_1c.t()) / 2.0;

    let mut sao_2c = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c);
    sao_2c.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c);
    let mut sao_2c_h = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c_h.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c_h);
    sao_2c_h.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c_h);

    for complex_symmetric in [false, true] {
        let sao_1c_norm = if complex_symmetric {
            &sao_1c_h
        } else {
            &sao_1c
        };
        let sao_2c_norm = if complex_symmetric {
            &sao_2c_h
        } else {
            &sao_2c
        };

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 1-RDM, Unrestricted, 1 electron
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao_1c_norm, complex_symmetric),
                det_c_arr(n1c, 37, sao_1c_norm, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 1.0, 0.0, 0.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao_1c_norm, complex_symmetric),
                det_c_arr(n1c, 11, sao_1c_norm, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 0.0, 1.0, 0.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_unres_c_i,
            &det_unres_c_j,
            |det| det.to_rdm1().unwrap(),
            &sao_1c,
            &sao_1c_h,
        );

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 1-RDM, Generalised, 1 electron
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_gen_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 35, sao_2c_norm, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_gen_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 59, sao_2c_norm, complex_symmetric)])
            .occupations(&[array![1.0, 0.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_gen_c_i,
            &det_gen_c_j,
            |det| det.to_rdm1().unwrap(),
            &sao_2c,
            &sao_2c_h,
        );

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 2-RDM, Restricted, 2 electrons
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_res_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 20, sao_1c_norm, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Restricted(2))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_res_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n1c, 49, sao_1c_norm, complex_symmetric)])
            .occupations(&[array![0.0, 0.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Restricted(2))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_res_c_i,
            &det_res_c_j,
            |det| det.to_rdm2().unwrap(),
            &sao_1c,
            &sao_1c_h,
        );

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 2-RDM, Unrestricted, 2 electrons αβ
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao_1c_norm, complex_symmetric),
                det_c_arr(n1c, 37, sao_1c_norm, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 1.0, 0.0, 0.0, 0.0],
                array![1.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao_1c_norm, complex_symmetric),
                det_c_arr(n1c, 11, sao_1c_norm, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 0.0, 1.0, 0.0, 0.0],
                array![0.0, 1.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_unres_c_i,
            &det_unres_c_j,
            |det| det.to_rdm2().unwrap(),
            &sao_1c,
            &sao_1c_h,
        );

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 2-RDM, Unrestricted, 2 electrons αα
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_unres_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 29, sao_1c_norm, complex_symmetric),
                det_c_arr(n1c, 37, sao_1c_norm, complex_symmetric),
            ])
            .occupations(&[
                array![1.0, 1.0, 0.0, 0.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_unres_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[
                det_c_arr(n1c, 49, sao_1c_norm, complex_symmetric),
                det_c_arr(n1c, 11, sao_1c_norm, complex_symmetric),
            ])
            .occupations(&[
                array![0.0, 0.0, 1.0, 1.0, 0.0],
                array![0.0, 0.0, 0.0, 0.0, 0.0],
            ])
            .baos(vec![&bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Unrestricted(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_unres_c_i,
            &det_unres_c_j,
            |det| det.to_rdm2().unwrap(),
            &sao_1c,
            &sao_1c_h,
        );

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 2-RDM, Generalised, 2 electrons
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_gen_c_i = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 35, sao_2c_norm, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 1.0, 0.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_gen_c_j = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
            .coefficients(&[det_c_arr(n2c, 59, sao_2c_norm, complex_symmetric)])
            .occupations(&[array![1.0, 0.0, 0.0, 0.0, 1.0]])
            .baos(vec![&bao_bf4, &bao_bf4])
            .mol(&mol_bf4)
            .structure_constraint(SpinConstraint::Generalised(2, false))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_gen_c_i,
            &det_gen_c_j,
            |det| det.to_rdm2().unwrap(),
            &sao_2c,
            &sao_2c_h,
        );
    }

    // ----------------
    // SpinOrbitCoupled
    // ----------------
    let bs12e = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs12o = BasisShell::new(
        1,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            1,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32e = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            true,
            SpinorParticleType::Fermion(None),
        )),
    );
    let bs32o = BasisShell::new(
        3,
        ShellOrder::Spinor(SpinorOrder::increasingm(
            3,
            false,
            SpinorParticleType::Fermion(None),
        )),
    );

    let batm_b0_soc = BasisAtom::new(&atm_b0, &[bs12e.clone(), bs32o.clone(), bs32e.clone()]);
    let batm_f0_soc = BasisAtom::new(&atm_f0, &[bs12o.clone()]);
    let batm_f1_soc = BasisAtom::new(&atm_f1, &[bs12e.clone()]);
    let batm_f2_soc = BasisAtom::new(&atm_f2, &[bs12o.clone()]);
    let batm_f3_soc = BasisAtom::new(&atm_f3, &[bs12e.clone()]);

    let bao_bf4_soc = BasisAngularOrder::new(&[
        batm_b0_soc,
        batm_f0_soc,
        batm_f1_soc,
        batm_f2_soc,
        batm_f3_soc,
    ]);
    let n2c_soc = bao_bf4_soc.n_funcs();

    let seed_2c_soc = Array2::<Complex<f64>>::from_shape_fn((n2c_soc, n2c_soc), |(i, j)| {
        Complex::new(
            ((8 * i * i + 16 * i * j + 12 * j) % 19).to_f64().unwrap(),
            ((2 * i + 29 * j * j + 79 * i * j) % 29).to_f64().unwrap(),
        ) / 53.0
    });
    let sao_2c_soc = seed_2c_soc.dot(&seed_2c_soc.t().map(|v| v.conj()));
    let sao_2c_soc_h = (&seed_2c_soc + &seed_2c_soc.t()) / 2.0;

    for complex_symmetric in [false, true] {
        let sao_2c_soc_norm = if complex_symmetric {
            &sao_2c_soc_h
        } else {
            &sao_2c_soc
        };

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 1-RDM, JAdapted, 1 electron
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_soc_c_i = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c_soc, 29, sao_2c_soc_norm, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_soc_c_j = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c_soc, 49, sao_2c_soc_norm, complex_symmetric)])
            .occupations(&[array![0.0, 0.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_soc_c_i,
            &det_soc_c_j,
            |det| det.to_rdm1().unwrap(),
            &sao_2c_soc,
            &sao_2c_soc_h,
        );

        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        // 2-RDM, JAdapted, 2 electrons
        // ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        let det_soc_c_i = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c_soc, 20, sao_2c_soc_norm, complex_symmetric)])
            .occupations(&[array![0.0, 1.0, 1.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        let det_soc_c_j = SlaterDeterminant::<Complex<f64>, SpinOrbitCoupled>::builder()
            .coefficients(&[det_c_arr(n2c_soc, 49, sao_2c_soc_norm, complex_symmetric)])
            .occupations(&[array![1.0, 1.0, 0.0, 0.0, 0.0]])
            .baos(vec![&bao_bf4_soc])
            .mol(&mol_bf4)
            .structure_constraint(SpinOrbitCoupled::JAdapted(1))
            .complex_symmetric(complex_symmetric)
            .threshold(1e-12)
            .build()
            .unwrap();
        check_rdm_overlap_cc(
            &det_soc_c_i,
            &det_soc_c_j,
            |det| det.to_rdm2().unwrap(),
            &sao_2c_soc,
            &sao_2c_soc_h,
        );
    }
}

#[test]
fn test_rdm_overlap_errors() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let mol_bf4 = Molecule::from_atoms(
        &[
            atm_b0.clone(),
            atm_f0.clone(),
            atm_f1.clone(),
            atm_f2.clone(),
            atm_f3.clone(),
        ],
        1e-7,
    );
    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));
    let bsp_p = BasisShell::new(1, ShellOrder::Pure(PureOrder::increasingm(1)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone()]);
    let batm_f3 = BasisAtom::new(&atm_f3, &[bss_p.clone(), bsp_c]);
    let batm_f3_pure = BasisAtom::new(&atm_f3, &[bss_p, bsp_p]);

    let bao_bf4 = BasisAngularOrder::new(&[
        batm_b0.clone(),
        batm_f0.clone(),
        batm_f1.clone(),
        batm_f2.clone(),
        batm_f3,
    ]);
    // Same number of functions as `bao_bf4`, but a different basis angular order.
    let bao_bf4_pure = BasisAngularOrder::new(&[batm_b0, batm_f0, batm_f1, batm_f2, batm_f3_pure]);
    let n1c = bao_bf4.n_funcs();
    let n2c = 2 * n1c;
    assert_eq!(bao_bf4_pure.n_funcs(), n1c);

    let seed_1c = Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
        Complex::new(
            ((7 * i * i + 11 * i * j + 13 * j) % 17).to_f64().unwrap(),
            ((5 * i + 23 * j * j + 29 * i * j) % 19).to_f64().unwrap(),
        ) / 13.0
    });
    let sao_1c = seed_1c.dot(&seed_1c.t().map(|v| v.conj()));
    let sao_1c_h = (&seed_1c + &seed_1c.t()) / 2.0;

    let mut sao_2c = Array2::<Complex<f64>>::zeros((n2c, n2c));
    sao_2c.slice_mut(s![0..n1c, 0..n1c]).assign(&sao_1c);
    sao_2c.slice_mut(s![n1c..n2c, n1c..n2c]).assign(&sao_1c);

    let det_c_arr = |n: usize, offset: usize| {
        Array2::<Complex<f64>>::from_shape_fn((n, 5), |(i, j)| {
            Complex::new(
                ((3 * i * i + 7 * i * j + 2 * j + offset) % 11)
                    .to_f64()
                    .unwrap(),
                ((5 * i + 4 * j * j + i * j + offset) % 13)
                    .to_f64()
                    .unwrap(),
            ) / 13.0
        })
    };

    let det_res = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[det_c_arr(n1c, 20)])
        .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Restricted(2))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_res = det_res.to_rdm1().unwrap();

    let det_unres = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[det_c_arr(n1c, 29), det_c_arr(n1c, 37)])
        .occupations(&[
            array![0.0, 1.0, 0.0, 0.0, 0.0],
            array![0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Unrestricted(2, false))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_unres = det_unres.to_rdm1().unwrap();

    let det_unres_inc = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[det_c_arr(n1c, 29), det_c_arr(n1c, 37)])
        .occupations(&[
            array![0.0, 1.0, 0.0, 0.0, 0.0],
            array![0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_unres_inc = det_unres_inc.to_rdm1().unwrap();

    let det_unres_cs = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[det_c_arr(n1c, 29), det_c_arr(n1c, 37)])
        .occupations(&[
            array![0.0, 1.0, 0.0, 0.0, 0.0],
            array![0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Unrestricted(2, false))
        .complex_symmetric(true)
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_unres_cs = det_unres_cs.to_rdm1().unwrap();

    let det_unres_pure = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[det_c_arr(n1c, 29), det_c_arr(n1c, 37)])
        .occupations(&[
            array![0.0, 1.0, 0.0, 0.0, 0.0],
            array![0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        .baos(vec![&bao_bf4_pure])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Unrestricted(2, false))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_unres_pure = det_unres_pure.to_rdm1().unwrap();

    let det_gen = SlaterDeterminant::<Complex<f64>, SpinConstraint>::builder()
        .coefficients(&[det_c_arr(n2c, 35)])
        .occupations(&[array![0.0, 1.0, 0.0, 0.0, 0.0]])
        .baos(vec![&bao_bf4, &bao_bf4])
        .mol(&mol_bf4)
        .structure_constraint(SpinConstraint::Generalised(2, false))
        .complex_symmetric(false)
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_gen = det_gen.to_rdm1().unwrap();

    let rdm_1_c_arr = |n: usize| {
        Array2::<Complex<f64>>::from_shape_fn((n1c, n1c), |(i, j)| {
            let v = ((n * n1c + i) * n1c + j).to_f64().unwrap();
            Complex::new(v, 1.0 - 0.5 * v) / 100.0
        })
    };
    let rdm1_aa_bb = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, false))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_c_arr(1), rdm_1_c_arr(2)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1)],   // α|α
            vec![(1, -1), (1, -1)], // β|β
        ]))
        .threshold(1e-12)
        .build()
        .unwrap();
    let rdm1_aa_ab = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, false))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![rdm_1_c_arr(1), rdm_1_c_arr(2)])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1)],  // α|α
            vec![(1, 1), (1, -1)], // α|β
        ]))
        .threshold(1e-12)
        .build()
        .unwrap();

    let s = Some(&sao_1c);
    let s_h = Some(&sao_1c_h);

    // Baseline
    assert!(rdm1_unres.overlap(&rdm1_unres, s, s_h).is_ok());
    assert!(rdm1_aa_bb.overlap(&rdm1_aa_bb, s, s_h).is_ok());

    // Missing metric
    assert!(rdm1_unres.overlap(&rdm1_unres, None, None).is_err());

    // Inconsistent structure constraints
    assert!(rdm1_res.overlap(&rdm1_unres, s, s_h).is_err());
    assert!(rdm1_unres.overlap(&rdm1_unres_inc, s, s_h).is_err());

    // Inconsistent basis angular orders
    assert!(rdm1_unres.overlap(&rdm1_unres_pure, s, s_h).is_err());

    // Inconsistent complex symmetry
    assert!(rdm1_unres.overlap(&rdm1_unres_cs, s, s_h).is_err());

    // Inconsistent unrestricted spin patterns
    assert!(rdm1_aa_bb.overlap(&rdm1_aa_ab, s, s_h).is_err());

    // Metrics of the wrong size
    assert!(rdm1_gen.overlap(&rdm1_gen, s, s_h).is_err());
    assert!(
        rdm1_unres
            .overlap(&rdm1_unres, Some(&sao_2c), None)
            .is_err()
    );
    assert!(rdm1_unres.overlap(&rdm1_unres, s, Some(&sao_2c)).is_err());
}
