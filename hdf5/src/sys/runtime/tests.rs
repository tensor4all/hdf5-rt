use super::*;

#[test]
fn test_hdf5_size_types_are_64_bit() {
    assert_eq!(std::mem::size_of::<hsize_t>(), 8);
    assert_eq!(std::mem::size_of::<hssize_t>(), 8);
    assert_eq!(H5S_UNLIMITED, !0u64);
    assert_eq!(H5F_UNLIMITED, !0u64);
}

#[test]
fn test_hdf5_version_stored() {
    // Initialize HDF5 library
    init(None).expect("Failed to initialize HDF5");

    // Version should be accessible after init
    let version = hdf5_version().expect("Version should be stored after init");

    // Version should be at least 1.10.4 (our minimum)
    assert!(
        hdf5_version_at_least(1, 10, 4),
        "Version {}.{}.{} should be at least 1.10.4",
        version.major,
        version.minor,
        version.micro
    );

    // Major version should be 1 or 2 (HDF5 2.0 released)
    assert!(
        version.major == 1 || version.major == 2,
        "Major version {} should be 1 or 2",
        version.major
    );

    // For HDF5 1.x, minor version should be at least 10
    // For HDF5 2.x, minor version starts from 0
    if version.major == 1 {
        assert!(
            version.minor >= 10,
            "For HDF5 1.x, minor version {} should be at least 10",
            version.minor
        );
    }

    // library_info() must be populated atomically alongside version and path
    let info = library_info().expect("library_info should be populated after init");
    assert_eq!(info.version, version);
    assert_eq!(Some(info.path), library_path());
}

#[test]
fn test_h5o_info1_t_type() {
    // H5O_info1_t should be a valid type with reasonable size
    let size = std::mem::size_of::<H5O_info1_t>();
    assert!(size > 0, "H5O_info1_t should have non-zero size");

    // Should be able to create a zeroed instance
    let info: H5O_info1_t = unsafe { std::mem::zeroed() };
    assert_eq!(info.fileno, 0);
    assert_eq!(info.addr, 0);
    assert_eq!(info.rc, 0);
    assert_eq!(info.num_attrs, 0);
}

fn full_mpio_probe(version: Version, family: Option<MpiFamily>) -> CandidateProbe {
    CandidateProbe {
        version,
        has_set_fapl_mpio: true,
        has_get_fapl_mpio: true,
        has_set_dxpl_mpio: true,
        has_get_dxpl_mpio: true,
        has_mpio_init_fn: version.major == 1,
        has_mpio_id_global: version.major == 2,
        detected_mpi_family: family,
    }
}

#[test]
fn test_probe_decision_hdf5_1x_and_2x_valid_mpio() {
    for ver in [
        Version { major: 1, minor: 10, micro: 4 },
        Version { major: 1, minor: 12, micro: 2 },
        Version { major: 1, minor: 14, micro: 6 },
    ] {
        let probe = full_mpio_probe(ver, Some(MpiFamily::OpenMpi));
        let cap = evaluate_candidate_probe(&probe, true, Some(MpiFamily::OpenMpi)).unwrap();
        assert_eq!(
            cap,
            MpioCapability::Available {
                driver_id_symbol: MpioDriverIdSymbol::H5fdMpioInit,
                mpi_family: Some(MpiFamily::OpenMpi),
            }
        );
    }

    let v2 = Version { major: 2, minor: 0, micro: 0 };
    let probe2 = full_mpio_probe(v2, Some(MpiFamily::Mpich));
    let cap2 = evaluate_candidate_probe(&probe2, true, Some(MpiFamily::Mpich)).unwrap();
    assert_eq!(
        cap2,
        MpioCapability::Available {
            driver_id_symbol: MpioDriverIdSymbol::H5fdMpioIdGlobal,
            mpi_family: Some(MpiFamily::Mpich),
        }
    );
}

#[test]
fn test_probe_decision_rejects_old_version_and_unsupported_major() {
    let old = Version { major: 1, minor: 10, micro: 3 };
    let probe_old = full_mpio_probe(old, None);
    assert_eq!(
        evaluate_candidate_probe(&probe_old, false, None),
        Err(CandidateRejection::UnsupportedHdf5Version(old))
    );
    assert_eq!(
        evaluate_candidate_probe(&probe_old, true, None),
        Err(CandidateRejection::UnsupportedHdf5Version(old))
    );

    let v3 = Version { major: 3, minor: 0, micro: 0 };
    let probe_v3 = CandidateProbe {
        version: v3,
        has_set_fapl_mpio: true,
        has_get_fapl_mpio: true,
        has_set_dxpl_mpio: true,
        has_get_dxpl_mpio: true,
        has_mpio_init_fn: true,
        has_mpio_id_global: true,
        detected_mpi_family: None,
    };
    assert_eq!(
        evaluate_candidate_probe(&probe_v3, true, None),
        Err(CandidateRejection::UnsupportedHdf5MajorForMpio(v3))
    );
    assert_eq!(
        evaluate_candidate_probe(&probe_v3, false, None),
        Ok(MpioCapability::Unavailable(MpioUnavailableReason::UnsupportedHdf5Major {
            version: v3,
        }))
    );
}

#[test]
fn test_probe_decision_rejects_missing_each_mpio_symbol() {
    let v1 = Version { major: 1, minor: 14, micro: 4 };
    let cases: [(&str, fn(&mut CandidateProbe)); 5] = [
        ("H5Pset_fapl_mpio", |p| p.has_set_fapl_mpio = false),
        ("H5Pget_fapl_mpio", |p| p.has_get_fapl_mpio = false),
        ("H5Pset_dxpl_mpio", |p| p.has_set_dxpl_mpio = false),
        ("H5Pget_dxpl_mpio", |p| p.has_get_dxpl_mpio = false),
        ("H5FD_mpio_init", |p| p.has_mpio_init_fn = false),
    ];
    for (sym, mutate) in cases {
        let mut probe = full_mpio_probe(v1, Some(MpiFamily::OpenMpi));
        mutate(&mut probe);
        assert_eq!(
            evaluate_candidate_probe(&probe, true, None),
            Err(CandidateRejection::MissingMpioSymbols(vec![sym])),
            "expected missing symbol {sym} to be rejected when require_mpio=true"
        );
        assert_eq!(
            evaluate_candidate_probe(&probe, false, None),
            Ok(MpioCapability::Unavailable(MpioUnavailableReason::MissingSymbols {
                missing: vec![sym],
            }))
        );
    }

    // On HDF5 2.x, H5FD_mpio_init alone without H5FD_MPIO_id_g must be rejected.
    let v2 = Version { major: 2, minor: 0, micro: 0 };
    let mut probe2 = full_mpio_probe(v2, None);
    probe2.has_mpio_id_global = false;
    probe2.has_mpio_init_fn = true;
    assert_eq!(
        evaluate_candidate_probe(&probe2, true, None),
        Err(CandidateRejection::MissingMpioSymbols(vec!["H5FD_MPIO_id_g"]))
    );
}

#[test]
fn test_probe_decision_mpi_family_mismatch() {
    let v1 = Version { major: 1, minor: 14, micro: 0 };
    let probe_mpich = full_mpio_probe(v1, Some(MpiFamily::Mpich));
    assert_eq!(
        evaluate_candidate_probe(&probe_mpich, true, Some(MpiFamily::OpenMpi)),
        Err(CandidateRejection::MpiFamilyMismatch {
            expected: MpiFamily::OpenMpi,
            found: MpiFamily::Mpich,
        })
    );
    // Inconclusive candidate family is permitted when required symbols are present.
    let probe_unknown = full_mpio_probe(v1, None);
    assert!(evaluate_candidate_probe(&probe_unknown, true, Some(MpiFamily::OpenMpi)).is_ok());
}

#[test]
fn test_validate_latched_info_no_silent_serial_fallback() {
    let serial_info = LibraryInfo {
        path: "libhdf5_serial.so".to_owned(),
        version: Version { major: 1, minor: 10, micro: 10 },
        mpio: MpioCapability::Unavailable(MpioUnavailableReason::MissingSymbols {
            missing: vec!["H5Pset_fapl_mpio"],
        }),
    };
    let parallel_info = LibraryInfo {
        path: "libhdf5_openmpi.so".to_owned(),
        version: Version { major: 1, minor: 10, micro: 10 },
        mpio: MpioCapability::Available {
            driver_id_symbol: MpioDriverIdSymbol::H5fdMpioInit,
            mpi_family: Some(MpiFamily::OpenMpi),
        },
    };

    // Serial latched + require_mpio => typed error (never silent fallback)
    assert!(matches!(
        validate_latched_info(&serial_info, &LibraryInitOptions::require_mpio()),
        Err(LibraryInitError::AlreadyLatchedWithoutMpio { .. })
    ));
    // Serial latched + non-mpio request => ok
    assert!(validate_latched_info(&serial_info, &LibraryInitOptions::new()).is_ok());
    // Parallel latched + non-mpio request => ok (same-process coexistence)
    assert!(validate_latched_info(&parallel_info, &LibraryInitOptions::new()).is_ok());
    // Parallel latched + matching family => ok
    assert!(validate_latched_info(
        &parallel_info,
        &LibraryInitOptions::require_mpio().with_mpi_family(MpiFamily::OpenMpi)
    )
    .is_ok());
    // Parallel latched + conflicting family => typed mismatch error
    assert_eq!(
        validate_latched_info(
            &parallel_info,
            &LibraryInitOptions::require_mpio().with_mpi_family(MpiFamily::Mpich)
        ),
        Err(LibraryInitError::AlreadyLatchedMpiFamilyMismatch {
            loaded_path: "libhdf5_openmpi.so".to_owned(),
            expected: MpiFamily::Mpich,
            found: MpiFamily::OpenMpi,
        })
    );
}

#[test]
fn test_parallel_candidate_paths_and_family_detection() {
    assert_eq!(detect_mpi_family_from_path("libhdf5_openmpi.so"), Some(MpiFamily::OpenMpi));
    assert_eq!(
        detect_mpi_family_from_path("/usr/lib/x86_64-linux-gnu/hdf5/openmpi/libhdf5.so"),
        Some(MpiFamily::OpenMpi)
    );
    assert_eq!(detect_mpi_family_from_path("libhdf5_mpich.so"), Some(MpiFamily::Mpich));
    assert_eq!(detect_mpi_family_from_path("libhdf5.so"), None);

    #[cfg(target_os = "linux")]
    {
        let ompi = parallel_library_candidates(Some(MpiFamily::OpenMpi));
        assert!(ompi.contains(&"libhdf5_openmpi.so"));
        assert!(!ompi.contains(&"libhdf5_mpich.so"));
        assert!(!ompi.iter().any(|p| p.contains("serial")));

        let mpich = parallel_library_candidates(Some(MpiFamily::Mpich));
        assert!(mpich.contains(&"libhdf5_mpich.so"));
        assert!(!mpich.contains(&"libhdf5_openmpi.so"));
        assert!(!mpich.iter().any(|p| p.contains("serial")));

        let both = parallel_library_candidates(None);
        assert!(both.contains(&"libhdf5_openmpi.so"));
        assert!(both.contains(&"libhdf5_mpich.so"));
        assert!(!both.iter().any(|p| p.contains("serial")));
    }
}

#[test]
fn test_raw_mpi_handle_abi_and_debug_without_mpi() {
    let mut dummy: u8 = 0;
    let ptr: *mut u8 = &mut dummy;
    let comm_ptr: RawMpiComm = ptr.into();
    let info_ptr: RawMpiInfo = std::ptr::null_mut::<c_void>().into();
    assert_eq!(comm_ptr.abi(), MpiHandleAbi::Pointer);
    assert_eq!(info_ptr.abi(), MpiHandleAbi::Pointer);
    assert!(format!("{comm_ptr:?}").contains("Pointer"));
    assert!(format!("{info_ptr:?}").contains("Pointer"));

    let comm_int: RawMpiComm = 42_i32.into();
    let info_int: RawMpiInfo = 0x1c00_0000_i32.into();
    assert_eq!(comm_int.abi(), MpiHandleAbi::Int);
    assert_eq!(info_int.abi(), MpiHandleAbi::Int);
    assert!(format!("{comm_int:?}").contains("Int(42)"));
    assert!(format!("{info_int:?}").contains("Int("));

    assert_eq!(MpiFamily::OpenMpi.handle_abi(), MpiHandleAbi::Pointer);
    assert_eq!(MpiFamily::Mpich.handle_abi(), MpiHandleAbi::Int);
}

#[test]
fn test_globals_h5fd_mpio_does_not_panic() {
    let mpio_id = *crate::globals::H5FD_MPIO;
    if has_mpio() {
        assert_ne!(mpio_id, H5I_INVALID_HID);
        assert!(mpio_id >= 0);
    } else {
        assert_eq!(mpio_id, H5I_INVALID_HID);
    }
}
