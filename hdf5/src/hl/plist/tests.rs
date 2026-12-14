use crate::hl::plist::dataset_transfer::{DatasetTransfer, MpioTransferMode};
use crate::hl::plist::file_access::{verify_mpio_driver_id, FileAccess};
use crate::sys::h5p::H5Pcreate;

use crate::globals::{H5P_FILE_ACCESS, H5P_FILE_CREATE};
use crate::internal_prelude::*;

use super::{PropertyList, PropertyListClass};

fn make_plists() -> (PropertyList, PropertyList) {
    let fapl = PropertyList::from_id(h5call!(H5Pcreate(*H5P_FILE_ACCESS)).unwrap()).unwrap();
    let fcpl = PropertyList::from_id(h5call!(H5Pcreate(*H5P_FILE_CREATE)).unwrap()).unwrap();
    (fapl, fcpl)
}

#[test]
pub fn test_class() {
    let (fapl, fcpl) = make_plists();
    assert_eq!(fapl.class().unwrap(), PropertyListClass::FileAccess);
    assert_eq!(fcpl.class().unwrap(), PropertyListClass::FileCreate);
}

#[test]
pub fn test_len() {
    let (fapl, fcpl) = make_plists();
    assert!(fapl.len() > 1);
    assert!(fcpl.len() > 1);
    assert_ne!(fapl.len(), fcpl.len());
}

#[test]
pub fn test_eq_ne() {
    let (fapl, fcpl) = make_plists();
    assert_eq!(fapl, fapl);
    assert_eq!(fcpl, fcpl);
    assert_ne!(fapl, fcpl);
}

#[test]
pub fn test_clone() {
    let (fapl, _) = make_plists();
    assert!(fapl.is_valid());
    let fapl_c = fapl.copy().unwrap();
    assert!(fapl.is_valid());
    assert!(fapl_c.is_valid());
    assert_eq!(fapl.refcount(), 1);
    assert_eq!(fapl_c.refcount(), 1);
    assert_eq!(fapl, fapl_c);
    assert_ne!(fapl.id(), fapl_c.id());
}

#[test]
pub fn test_debug() {
    let (fapl, fcpl) = make_plists();
    assert_eq!(format!("{:?}", fapl), "<HDF5 property list: file access>");
    assert_eq!(format!("{:?}", fcpl), "<HDF5 property list: file create>");
}

#[test]
pub fn test_verify_mpio_driver_id_logic() {
    // Matching valid positive driver IDs pass.
    assert!(verify_mpio_driver_id(42, 42).is_ok());

    // Mismatched driver ID (e.g. SEC2 instead of MPIO) must error.
    assert_err!(verify_mpio_driver_id(10, 42), "FAPL driver verification failed");

    // Invalid expected MPIO driver ID (serial library) must error even if actual matches it.
    assert_err!(
        verify_mpio_driver_id(H5I_INVALID_HID, H5I_INVALID_HID),
        "MPIO driver ID is invalid"
    );
    assert_err!(verify_mpio_driver_id(10, H5I_INVALID_HID), "MPIO driver ID is invalid");

    // Invalid actual driver ID must error.
    assert_err!(verify_mpio_driver_id(H5I_INVALID_HID, 42), "invalid driver ID");
    assert_err!(verify_mpio_driver_id(-5, 42), "invalid driver ID");
}

#[test]
pub fn test_fapl_driver_id_check_on_serial_fapls() {
    for fapl in [
        FileAccess::try_new().unwrap(),
        FileAccess::build().sec2().finish().unwrap(),
        FileAccess::build().core().finish().unwrap(),
        FileAccess::build().stdio().finish().unwrap(),
    ] {
        assert!(!fapl.is_mpio_driver().unwrap());
        assert!(fapl.verify_mpio_driver().is_err());
    }
}

#[test]
pub fn test_dxpl_non_mutation_and_vlen_reads() {
    use hdf5_types::VarLenUnicode;
    use std::str::FromStr;

    let dxpl = DatasetTransfer::try_new().unwrap();
    assert_eq!(dxpl.class().unwrap(), PropertyListClass::DataTransfer);
    let snapshot = dxpl.copy().unwrap();
    assert_eq!(dxpl, snapshot);
    assert!(format!("{dxpl:?}").contains("DatasetTransfer"));

    // On a serial HDF5 library, setting/getting MPIO mode must return an error, never panic.
    if !crate::sys::has_mpio() {
        assert!(DatasetTransfer::build().collective().finish().is_err());
        assert!(DatasetTransfer::build().independent().finish().is_err());
        assert!(dxpl.mpio_xfer_mode().is_err());
    } else {
        let coll = DatasetTransfer::build().collective().finish().unwrap();
        assert_eq!(coll.mpio_xfer_mode().unwrap(), MpioTransferMode::Collective);
        let indep = DatasetTransfer::build().independent().finish().unwrap();
        assert_eq!(indep.mpio_xfer_mode().unwrap(), MpioTransferMode::Independent);
    }

    // Passing a caller-supplied DXPL to Reader must NOT mutate it and must preserve vlen reads.
    with_tmp_file(|file| {
        let vals = vec![
            VarLenUnicode::from_str("hello").unwrap(),
            VarLenUnicode::from_str("parallel-hdf5").unwrap(),
        ];
        let ds = file.new_dataset_builder().with_data(&vals).create("vlen_str").unwrap();
        let read_back = ds.as_reader().dxpl(&dxpl).read_1d::<VarLenUnicode>().unwrap();
        assert_eq!(read_back.to_vec(), vals);
        // Caller's DXPL must still be identical to the pre-read snapshot (not mutated).
        assert_eq!(dxpl, snapshot);

        // Reuse the same DXPL for a typed write and read.
        let ds_i32 = file.new_dataset::<i32>().shape([4]).create("nums").unwrap();
        ds_i32.as_writer().dxpl(&dxpl).write_slice_raw(&[10, 20, 30, 40], 0..4).unwrap();
        let mut out = [0i32; 4];
        assert_eq!(ds_i32.as_reader().dxpl(&dxpl).read_slice_into_raw(0..4, &mut out).unwrap(), 4);
        assert_eq!(out, [10, 20, 30, 40]);
        assert_eq!(dxpl, snapshot);
    });
}

#[test]
pub fn test_file_open_as_with_plists_and_mpio_append_rejection() {
    with_tmp_path(|path| {
        let fapl = FileAccess::build().sec2().finish().unwrap();
        let file = File::open_as_with_plists(&path, OpenMode::Create, &fapl, None).unwrap();
        file.create_group("g").unwrap();
        file.close().unwrap();

        let reopened = File::open_as_with_plists(&path, OpenMode::Read, &fapl, None).unwrap();
        reopened.group("g").unwrap();
    });

    #[cfg(feature = "mpio")]
    with_tmp_path(|path| {
        // OpenMode::Append with MPIO must be rejected before any filesystem/MPI call.
        let err = FileBuilder::new()
            .with_fapl(|p| unsafe { p.mpio(0_i32, 0_i32) })
            .open_as(&path, OpenMode::Append)
            .unwrap_err();
        assert!(
            err.to_string().contains("OpenMode::Append is not supported with the MPIO file driver"),
            "unexpected error: {err}"
        );
    });
}
