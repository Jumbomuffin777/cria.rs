//! Sums over the rows of a cube, with the row widths that all kinds of devices need.

#![cfg(feature = "gpu")]

#[path = "common/gpu.rs"]
mod gpu;

use cubecl::client::Client;

/// Rows of the width that kernels use here, and narrower ones, of which a subgroup holds more.
fn rows_add_up(_: &str, c: Client) {
    let hardware = &c.properties().hardware;
    let (least, most) = (hardware.plane_size_min, hardware.plane_size_max);
    println!("{least} to {most} lanes per subgroup");
    assert!(cria_kernels::supports_lanes(least, most));
    let own = least.min(32) as usize;
    for units in [32, 64, 128, 256] {
        // Whole numbers have exact sums.
        let values: Vec<f32> = (0..units).map(|i| (i * i * 7 % 61) as f32).collect();
        let counts: Vec<u32> = (0..units as u32).map(|i| i % 13).collect();
        let widths = [8, 16, 32].into_iter().filter(|&lanes| lanes <= own);
        for lanes in widths.map(Some).chain([None]) {
            let found = cria_kernels::check_rows(&c, lanes, &values, &counts);
            let lanes = lanes.unwrap_or(own);
            assert_eq!(found.len(), units / lanes);
            for (row, found) in found.iter().enumerate() {
                let own = row * lanes..(row + 1) * lanes;
                let expected = [
                    values[own.clone()].iter().sum(),
                    counts[own.clone()].iter().sum::<u32>() as f32,
                    values[own].iter().copied().fold(0.0, f32::max),
                ];
                assert_eq!(
                    *found, expected,
                    "row {row} of {units} units, {lanes} lanes"
                );
            }
        }
    }
}

gpu::gpu_tests! {
    rows_add_up: crate::rows_add_up;
}
