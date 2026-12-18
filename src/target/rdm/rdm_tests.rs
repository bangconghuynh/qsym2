use ndarray::{Array1, Array2, Array3, Array4, array};
use ndarray_linalg::assert_close_l2;
use num::ToPrimitive;
use num_complex::Complex;

use crate::angmom::spinor_rotation_3d::{SpinConstraint, SpinOrbitCoupled};
use crate::auxiliary::atom::{Atom, ElementMap};
use crate::auxiliary::molecule::Molecule;
use crate::basis::ao::{
    BasisAngularOrder, BasisAtom, BasisShell, CartOrder, PureOrder, ShellOrder, SpinorOrder,
    SpinorParticleType,
};
use crate::symmetry::symmetry_transformation::SpinUnitaryTransformable;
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
    let bsd_c = BasisShell::new(2, ShellOrder::Cart(CartOrder::lex(2)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone(), bsp_c.clone(), bsd_c]);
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
    let bsd_c = BasisShell::new(2, ShellOrder::Cart(CartOrder::lex(2)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone(), bsp_c.clone(), bsd_c]);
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
fn test_rdm_unrestricted_spin_flips() {
    let emap = ElementMap::new();
    let atm_b0 = Atom::from_xyz("B 0.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f0 = Atom::from_xyz("F 1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f1 = Atom::from_xyz("F 0.0 1.0 0.0", &emap, 1e-7).unwrap();
    let atm_f2 = Atom::from_xyz("F -1.0 0.0 0.0", &emap, 1e-7).unwrap();
    let atm_f3 = Atom::from_xyz("F 0.0 -1.0 0.0", &emap, 1e-7).unwrap();

    let bss_p = BasisShell::new(0, ShellOrder::Pure(PureOrder::increasingm(0)));
    let bsp_c = BasisShell::new(1, ShellOrder::Cart(CartOrder::lex(1)));
    let bsd_c = BasisShell::new(2, ShellOrder::Cart(CartOrder::lex(2)));

    let batm_b0 = BasisAtom::new(&atm_b0, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f0 = BasisAtom::new(&atm_f0, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f1 = BasisAtom::new(&atm_f1, &[bss_p.clone(), bsp_c.clone(), bsd_c.clone()]);
    let batm_f2 = BasisAtom::new(&atm_f2, &[bss_p.clone(), bsp_c.clone(), bsd_c]);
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

    let dmat_y = array![[0.0, -1.0], [1.0, 0.0]].map(Complex::from);

    // ------
    // 1-RDMs
    // ------
    let rdm_1_unres_r_arr = |n: usize| {
        Array2::<f64>::from_shape_fn((bao_bf4.n_funcs(), bao_bf4.n_funcs()), |(i, j)| {
            ((i * n + j) * n).to_f64().unwrap()
        })
    };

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
