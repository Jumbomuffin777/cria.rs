//! Device memory that stays where it is, and host memory for uploads.

use cubecl::MemoryScope;
use cubecl::bytes::Bytes;
use cubecl::prelude::Client;
use cubecl_environment::stream::StreamId;

/// Run `load` with an allocation of its own for every buffer. Weights and the buffers of an engine live as long
/// as the engine, so they need no room to grow. Pools would add some, and CubeCL moves the pages of a pool
/// before it records a step. For large models that needs room for two copies.
///
/// All `clients` work on `stream`. CubeCL opens such a window on the stream of the thread, and not on that of
/// the client, so the thread has to join it.
pub(crate) fn fixed<R: Send>(
    clients: &[Client],
    stream: StreamId,
    load: impl FnOnce() -> R + Send,
) -> R {
    fn within<'a, R: Send>(clients: &'a [Client], load: Box<dyn FnOnce() -> R + Send + 'a>) -> R {
        match clients.split_first() {
            Some((client, rest)) => {
                client.memory_persistent_allocation((), move |()| within(rest, load))
            }
            None => load(),
        }
    }
    stream.executes(|| within(clients, Box::new(load)))
}

/// Zeroed host memory for an upload of `len` bytes.
pub(crate) fn upload_buffer(len: usize) -> Bytes {
    #[cfg(target_os = "macos")]
    if let Ok(memory) = memmap2::MmapMut::map_anon(len) {
        // SAFETY: the system fills new memory with zeros.
        return unsafe { Bytes::from_controller(Box::new(mapped::Mapped(memory)), len) };
    }
    Bytes::from_bytes_vec(vec![0; len])
}

/// Memory straight from the system. It goes back there at once, while the heap of macOS keeps large blocks that
/// were freed. The GPU of a Mac needs the same memory.
#[cfg(target_os = "macos")]
mod mapped {
    use cubecl_environment::bytes::{
        AccessError, AccessPolicy, AllocationController, AllocationProperty,
    };
    use std::mem::MaybeUninit;

    pub(super) struct Mapped(pub(super) memmap2::MmapMut);

    impl AllocationController for Mapped {
        fn alloc_align(&self) -> usize {
            // Pages have a much larger one, but no value needs more.
            align_of::<u128>()
        }

        fn property(&self) -> AllocationProperty {
            AllocationProperty::Other
        }

        unsafe fn memory_mut(
            &mut self,
            _: AccessPolicy,
        ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
            let (start, len) = (self.0.as_mut_ptr().cast(), self.0.len());
            // SAFETY: the mapping lives as long as `self`, and the caller only writes initialized bytes.
            Ok(unsafe { std::slice::from_raw_parts_mut(start, len) })
        }

        fn memory(&self, _: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
            // SAFETY: the mapping lives as long as `self`, and all of it is initialized.
            Ok(unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len()) })
        }
    }
}

/// Bytes on the device in allocations of their own, and in pools, for the stream of `client`.
pub(crate) fn held(client: &Client) -> (u64, u64) {
    let (mut fixed, mut pooled) = (0, 0);
    for stream in client.memory_report(MemoryScope::CurrentStream).streams {
        fixed += stream.pools.persistent.usage.bytes_reserved;
        let pools = stream.pools.dynamic.iter();
        pooled += pools.map(|pool| pool.usage.bytes_reserved).sum::<u64>();
    }
    (fixed, pooled)
}
