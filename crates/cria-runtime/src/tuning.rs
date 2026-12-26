//! Fastest kernel variants of a device, kept in a SQLite file.
//!
//! Variants give the same results at different speed, and the best one depends on the device, the
//! backend and even the driver. An entry is only used when all of these and the kernel sources are
//! unchanged.

use crate::RuntimeError;
use cria_planner::GpuDeviceInfo;
use rusqlite::{Connection, OptionalExtension, params};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Where tuned kernels are kept.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Tuning {
    /// The user's cache directory, or `CRIA_CACHE_DIR`.
    #[default]
    Shared,
    File(PathBuf),
    /// Use the built-in choices.
    Off,
}

impl std::str::FromStr for Tuning {
    type Err = std::convert::Infallible;

    /// `auto`, `off`, or the path of a file.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "auto" => Self::Shared,
            "off" => Self::Off,
            path => Self::File(path.into()),
        })
    }
}

impl Tuning {
    pub fn path(&self) -> Option<PathBuf> {
        match self {
            Self::Off => None,
            Self::File(path) => Some(path.clone()),
            Self::Shared => {
                let dir = |name| std::env::var_os(name).map(PathBuf::from);
                let base = dir("CRIA_CACHE_DIR").or_else(|| {
                    let home = || dir("HOME").map(|home| home.join(".cache"));
                    let user = dir("LOCALAPPDATA").or_else(|| dir("XDG_CACHE_HOME"));
                    Some(user.or_else(home)?.join("cria"))
                })?;
                Some(base.join("tuning.sqlite3"))
            }
        }
    }
}

/// What a measurement depends on besides the operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneDevice {
    pub device: String,
    pub backend: String,
    pub driver: String,
    /// Fingerprint of the kernel sources.
    pub kernels: String,
}

impl TuneDevice {
    pub fn new(gpu: &GpuDeviceInfo, backend: &str) -> Self {
        let device = match (gpu.device_id, gpu.sm_count) {
            (Some(id), _) => format!("{} ({id:04x})", gpu.name),
            // Apple sells the same GPU with different numbers of cores.
            (None, Some(cores)) if gpu.supports_metal => format!("{} ({cores} cores)", gpu.name),
            (None, _) => gpu.name.clone(),
        };
        Self {
            device,
            backend: backend.into(),
            driver: gpu.driver_version.clone().unwrap_or_default(),
            kernels: format!("{:016x}", cria_kernels::batch::kernel_revision()),
        }
    }
}

/// One tuned operation: a kernel with its matrix shape, data type and rows per step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Operation {
    pub name: &'static str,
    pub shape: [usize; 2],
    pub dtype: &'static str,
    pub rows: usize,
}

/// The fastest variant of an operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Winner {
    /// Batch rows per plane. Zero turns grouping off for experts.
    pub tile: usize,
    /// Weight rows per plane.
    pub run: usize,
    pub split: bool,
    pub microseconds: f64,
    /// Time of the built-in choice.
    pub default_microseconds: f64,
}

pub struct TuneCache {
    db: Connection,
    device: TuneDevice,
}

fn failed(e: rusqlite::Error) -> RuntimeError {
    RuntimeError::Model(format!("tuning cache: {e}"))
}

impl TuneCache {
    pub fn open(path: &Path, device: TuneDevice) -> Result<Self, RuntimeError> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| RuntimeError::Model(format!("{}: {e}", dir.display())))?;
        }
        let db = Connection::open(path).map_err(failed)?;
        // Several processes may tune at the same time.
        db.busy_timeout(Duration::from_secs(5)).map_err(failed)?;
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS winners (
                device TEXT NOT NULL,
                backend TEXT NOT NULL,
                driver TEXT NOT NULL,
                kernels TEXT NOT NULL,
                operation TEXT NOT NULL,
                outputs INTEGER NOT NULL,
                inputs INTEGER NOT NULL,
                dtype TEXT NOT NULL,
                rows INTEGER NOT NULL,
                tile INTEGER NOT NULL,
                run INTEGER NOT NULL,
                split INTEGER NOT NULL,
                microseconds REAL NOT NULL,
                default_microseconds REAL NOT NULL,
                PRIMARY KEY (device, backend, driver, kernels, operation, outputs, inputs, dtype, rows)
            ) WITHOUT ROWID;",
        )
        .map_err(failed)?;
        Ok(Self { db, device })
    }

    pub fn find(&self, op: &Operation) -> Result<Option<Winner>, RuntimeError> {
        let d = &self.device;
        self.db
            .query_row(
                "SELECT tile, run, split, microseconds, default_microseconds FROM winners
                 WHERE device = ?1 AND backend = ?2 AND driver = ?3 AND kernels = ?4
                   AND operation = ?5 AND outputs = ?6 AND inputs = ?7 AND dtype = ?8 AND rows = ?9",
                params![
                    d.device,
                    d.backend,
                    d.driver,
                    d.kernels,
                    op.name,
                    op.shape[0] as i64,
                    op.shape[1] as i64,
                    op.dtype,
                    op.rows as i64
                ],
                |row| {
                    Ok(Winner {
                        tile: row.get::<_, i64>(0)? as usize,
                        run: row.get::<_, i64>(1)? as usize,
                        split: row.get(2)?,
                        microseconds: row.get(3)?,
                        default_microseconds: row.get(4)?,
                    })
                },
            )
            .optional()
            .map_err(failed)
    }

    /// Store new winners, and drop those of older drivers and kernels on this device.
    pub fn store(&mut self, winners: &[(Operation, Winner)]) -> Result<(), RuntimeError> {
        if winners.is_empty() {
            return Ok(());
        }
        let d = &self.device;
        let change = self.db.transaction().map_err(failed)?;
        change
            .execute(
                "DELETE FROM winners WHERE device = ?1 AND backend = ?2
                 AND (driver <> ?3 OR kernels <> ?4)",
                params![d.device, d.backend, d.driver, d.kernels],
            )
            .map_err(failed)?;
        for (op, w) in winners {
            change
                .execute(
                    "INSERT OR REPLACE INTO winners VALUES
                     (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                    params![
                        d.device,
                        d.backend,
                        d.driver,
                        d.kernels,
                        op.name,
                        op.shape[0] as i64,
                        op.shape[1] as i64,
                        op.dtype,
                        op.rows as i64,
                        w.tile as i64,
                        w.run as i64,
                        w.split,
                        w.microseconds,
                        w.default_microseconds
                    ],
                )
                .map_err(failed)?;
        }
        change.commit().map_err(failed)
    }

    /// Forget everything about this device and backend.
    pub fn clear(&mut self) -> Result<(), RuntimeError> {
        let d = &self.device;
        self.db
            .execute(
                "DELETE FROM winners WHERE device = ?1 AND backend = ?2",
                params![d.device, d.backend],
            )
            .map(|_| ())
            .map_err(failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_are_valid_for_one_device_driver_and_kernel_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new/tuning.sqlite3");
        let device = TuneDevice {
            device: "Test GPU".into(),
            backend: "cuda".into(),
            driver: "1.0".into(),
            kernels: "aa".into(),
        };
        let op = Operation {
            name: "product",
            shape: [2048, 4096],
            dtype: "mxfp8",
            rows: 8,
        };
        let winner = Winner {
            tile: 8,
            run: 2,
            split: false,
            microseconds: 30.0,
            default_microseconds: 45.0,
        };
        let open = |d: &TuneDevice| TuneCache::open(&path, d.clone()).unwrap();
        assert_eq!(open(&device).find(&op).unwrap(), None);
        open(&device).store(&[(op, winner)]).unwrap();
        // Another process finds it, and nothing that differs in any part of the key does.
        assert_eq!(open(&device).find(&op).unwrap(), Some(winner));
        for other in [
            Operation { rows: 16, ..op },
            Operation {
                shape: [4096, 2048],
                ..op
            },
            Operation {
                dtype: "bf16",
                ..op
            },
            Operation {
                name: "other",
                ..op
            },
        ] {
            assert_eq!(open(&device).find(&other).unwrap(), None);
        }
        let vulkan = TuneDevice {
            backend: "vulkan".into(),
            ..device.clone()
        };
        assert_eq!(open(&vulkan).find(&op).unwrap(), None);
        open(&vulkan).store(&[(op, winner)]).unwrap();

        // A new driver starts over and removes the old entries, but only its own backend's.
        for newer in [
            TuneDevice {
                driver: "2.0".into(),
                ..device.clone()
            },
            TuneDevice {
                kernels: "bb".into(),
                ..device.clone()
            },
        ] {
            open(&device).store(&[(op, winner)]).unwrap();
            assert_eq!(open(&newer).find(&op).unwrap(), None);
            open(&newer).store(&[(op, winner)]).unwrap();
            assert_eq!(open(&device).find(&op).unwrap(), None);
            assert_eq!(open(&newer).find(&op).unwrap(), Some(winner));
        }
        assert_eq!(open(&vulkan).find(&op).unwrap(), Some(winner));
        open(&vulkan).clear().unwrap();
        assert_eq!(open(&vulkan).find(&op).unwrap(), None);
    }
}
