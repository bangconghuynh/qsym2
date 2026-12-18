use ndarray::{Array1, Array2, Array3, Array4};
use num::ToPrimitive;
use num_complex::Complex;

use crate::angmom::spinor_rotation_3d::{SpinConstraint, SpinOrbitCoupled};
use crate::auxiliary::atom::{Atom, ElementMap};
use crate::auxiliary::molecule::Molecule;
use crate::basis::ao::{
    BasisAngularOrder, BasisAtom, BasisShell, CartOrder, PureOrder, ShellOrder, SpinorOrder,
    SpinorParticleType,
};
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
    let rdm_2_unres_r_arr = Array4::<f64>::from_shape_fn(
        (
            bao_bf4.n_funcs(),
            bao_bf4.n_funcs(),
            bao_bf4.n_funcs(),
            bao_bf4.n_funcs(),
        ),
        |(i, j, k, l)| (i + j + k + l).to_f64().unwrap(),
    );
    let rdm_2_unres_r_build = RDM::builder()
        .structure_constraint(SpinConstraint::Unrestricted(2, true))
        .baos(vec![&bao_bf4])
        .mol(&mol_bf4)
        .complex_symmetric(false)
        .rdms(vec![
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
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
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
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
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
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
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
            rdm_2_unres_r_arr.clone(),
        ])
        .unrestricted_spin_patterns(Some(vec![
            vec![(1, 1), (1, 1), (1, 1), (1, 1)],     // αα|αα
            vec![(1, 1), (1, -1), (1, 1), (1, -1)],   // αβ|αβ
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
